import argparse
import torch
from typing import Dict, Any, List, Tuple
from transformers import GPT2Tokenizer

from models.hrm_nlp import HRM_NLP, HRM_NLP_InnerCarry


def load_checkpoint(path: str, device: str):
    ckpt = torch.load(path, map_location=device)
    return ckpt


def build_model_from_ckpt(ckpt: Dict[str, Any], device: str) -> Tuple[HRM_NLP, Dict[str, Any]]:
    cfg = ckpt.get("cfg", None)
    meta = ckpt.get("meta", None)

    if cfg is None or meta is None:
        raise ValueError("Checkpoint missing 'cfg' or 'meta'. Use checkpoints saved by train_nlp.py")

    model_cfg = dict(
        batch_size=1,
        seq_len=meta["seq_len"],
        vocab_size=meta["vocab_size"],
        H_cycles=cfg.get("H_cycles", 2),
        L_cycles=cfg.get("L_cycles", 2),
        H_layers=cfg.get("H_layers", 2),
        L_layers=cfg.get("L_layers", 2),
        hidden_size=cfg.get("hidden_size", 384),
        expansion=cfg.get("expansion", 2.0),
        num_heads=cfg.get("num_heads", 6),
        pos_encodings=cfg.get("pos_encodings", "rope"),
        rms_norm_eps=1e-5,
        rope_theta=cfg.get("rope_theta", 10000.0),
        halt_max_steps=cfg.get("halt_max_steps", 1),
        halt_exploration_prob=cfg.get("halt_exploration_prob", 0.0),
        forward_dtype=cfg.get("forward_dtype", "bfloat16"),
    )

    model = HRM_NLP(model_cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval()
    return model, meta


@torch.no_grad()
def sample_next_token(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> int:
    # logits shape: [B, T, V]; take last timestep
    logits = logits[:, -1, :]  # [B, V]

    # Guard against NaNs/Infs
    logits = torch.nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)

    if temperature <= 0:
        return int(torch.argmax(logits, dim=-1).item())

    logits = logits / max(1e-8, temperature)

    # Top-k filtering
    if top_k > 0:
        v, _ = torch.topk(logits, k=min(top_k, logits.size(-1)))
        min_keep = v[:, -1].unsqueeze(-1)
        logits = torch.where(logits < min_keep, torch.full_like(logits, float("-inf")), logits)

    # Top-p (nucleus) filtering
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        mask = cumprobs > top_p
        # ensure at least one token remains
        mask[..., 1:] = mask[..., :-1].clone()
        mask[..., 0] = False
        sorted_logits = torch.where(mask, torch.full_like(sorted_logits, float("-inf")), sorted_logits)
        logits = torch.full_like(logits, float("-inf"))
        logits.scatter_(1, sorted_indices, sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    # if all probabilities are zero due to filtering, fall back to argmax
    if torch.all(probs == 0):
        return int(torch.argmax(logits, dim=-1).item())
    token = torch.multinomial(probs, num_samples=1)
    return int(token.item())


def autoregressive_generate(
    model: HRM_NLP,
    tokenizer: GPT2Tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    device: str,
) -> str:
    tokenizer.pad_token = tokenizer.eos_token
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    # For HF fast tokenizers, enc is a BatchEncoding; access underlying tensor then move to device
    prompt_ids = torch.as_tensor(enc["input_ids"]).to(torch.device(device))

    # limit context to model window
    seq_len = model.config.seq_len
    input_ids = prompt_ids[:, -seq_len:]

    B = input_ids.shape[0]
    generated: List[int] = []

    for _ in range(max_new_tokens):
        # right-pad to window if shorter
        if input_ids.shape[1] < seq_len:
            pad_len = seq_len - input_ids.shape[1]
            eos_id = tokenizer.eos_token_id if isinstance(tokenizer.eos_token_id, int) else 0
            pad = torch.full((B, pad_len), int(eos_id), dtype=input_ids.dtype, device=torch.device(device))
            model_input = torch.cat([input_ids, pad], dim=1)
        else:
            model_input = input_ids[:, -seq_len:]

        batch = {
            "input_ids": model_input,
            "attention_mask": torch.ones_like(model_input, device=device),
        }

        # Create fresh carry for this step (hierarchical reasoning happens inside)
        # IMPORTANT: Use the actual content length to pick last-token logits
        carry = model.initial_carry(batch_size=B)

        # Get logits directly from the inner loop to avoid extra forward calls
        _, logits, _ = model.inner(carry, batch)  # [B, T, V] aligned with model_input length (seq_len)
        # Use the position of the last real token in model_input to pick logits
        cur_len = min(input_ids.shape[1], seq_len)
        logits = logits[:, cur_len - 1:cur_len, :]

        next_token = sample_next_token(logits, temperature=max(1e-8, temperature), top_k=top_k, top_p=top_p)

        # Avoid generating EOS/pad immediately; if sampled EOS/pad at first step, resample greedily
        eos_id = tokenizer.eos_token_id if isinstance(tokenizer.eos_token_id, int) else -1
        pad_id = tokenizer.pad_token_id if isinstance(tokenizer.pad_token_id, int) else -2
        if next_token in (eos_id, pad_id):
            greedy = int(torch.argmax(logits[:, -1, :], dim=-1).item())
            if greedy not in (eos_id, pad_id):
                next_token = greedy

        next_token_tensor = torch.tensor([[next_token]], device=device, dtype=input_ids.dtype)

        # Update running context (unbounded), window will slide automatically
        input_ids = torch.cat([input_ids, next_token_tensor], dim=1)
        generated.append(next_token)

        # Optional early stop on EOS to prevent generating padding forever
        if next_token == tokenizer.eos_token_id:
            break

    # Decode prompt + generated to maximize observable text
    if generated:
        full_ids = torch.cat([prompt_ids, torch.tensor([generated], device=torch.device(device), dtype=prompt_ids.dtype)], dim=1)
    else:
        full_ids = prompt_ids
    text = tokenizer.decode(full_ids[0].tolist(), skip_special_tokens=True)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint saved by train_nlp.py")
    ap.add_argument("--prompt", type=str, default="Once upon a time")
    ap.add_argument("--tokenizer_name", type=str, default="gpt2")
    ap.add_argument("--max_tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = args.device
    ckpt = load_checkpoint(args.checkpoint, device=device)
    model, meta = build_model_from_ckpt(ckpt, device=device)

    tokenizer = GPT2Tokenizer.from_pretrained(args.tokenizer_name)
    tokenizer.pad_token = tokenizer.eos_token

    out = autoregressive_generate(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        device=device,
    )
    # Always print prompt + generation (already concatenated inside), fallback to prompt if empty
    print(out if len(out.strip()) > 0 else args.prompt)


if __name__ == "__main__":
    main()