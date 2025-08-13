import os
import math
import argparse
from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import TextDataset, TextDatasetConfig
from models.hrm_nlp import HRM_NLP, HRM_NLP_InnerCarry

# Optional: HuggingFace datasets for large-scale corpora
try:
    from datasets import load_dataset as hf_load_dataset  # type: ignore
    HF_DATASETS_AVAILABLE = True
except Exception:
    hf_load_dataset = None  # type: ignore
    HF_DATASETS_AVAILABLE = False


@dataclass
class TrainConfig:
    # Data
    data_path: str = "data"
    tokenizer_name: str = "gpt2"
    max_seq_len: int = 512
    # HF dataset options
    hf_dataset: Optional[str] = None         # e.g. "rumbleFTW/wikipedia-20220301-en-raw"
    hf_split_train: str = "train"
    hf_split_val: str = "validation"
    hf_text_field: Optional[str] = None
    hf_streaming: bool = False
    # HF dataset options
    hf_dataset: Optional[str] = None         # e.g. "rumbleFTW/wikipedia-20220301-en-raw"
    hf_split_train: str = "train"
    hf_split_val: str = "validation"
    hf_text_field: Optional[str] = None
    hf_streaming: bool = False
    # HF dataset options
    hf_dataset: Optional[str] = None         # e.g. "rumbleFTW/wikipedia-20220301-en-raw"
    hf_split_train: str = "train"
    hf_split_val: str = "validation"
    hf_text_field: Optional[str] = None
    hf_streaming: bool = False
    # HF dataset opts
    hf_dataset: Optional[str] = None         # e.g. "rumbleFTW/wikipedia-20220301-en-raw"
    hf_split_train: str = "train"
    hf_split_val: str = "validation"
    hf_text_field: Optional[str] = None
    hf_streaming: bool = False
    # HF dataset opts
    hf_dataset: Optional[str] = None         # e.g. "rumbleFTW/wikipedia-20220301-en-raw"
    hf_split_train: str = "train"
    hf_split_val: str = "validation"
    hf_text_field: Optional[str] = None
    hf_streaming: bool = False
    hf_dataset: Optional[str] = None         # e.g. "rumbleFTW/wikipedia-20220301-en-raw"
    hf_split_train: str = "train"            # split name for training
    hf_split_val: str = "validation"         # split name for validation (fallback to subset of train if missing)
    hf_text_field: Optional[str] = None      # text column if dataset is dict-based; if None, will probe common fields
    hf_streaming: bool = False               # use streaming mode for very large datasets

    # Model
    hidden_size: int = 384
    num_heads: int = 6
    expansion: float = 2.0
    H_layers: int = 2
    L_layers: int = 2
    H_cycles: int = 2
    L_cycles: int = 2
    pos_encodings: str = "rope"  # rope | learned
    rope_theta: float = 10000.0
    halt_max_steps: int = 1
    halt_exploration_prob: float = 0.0
    forward_dtype: str = "bfloat16"

    # Train
    batch_size: int = 8
    epochs: int = 1
    lr: float = 3e-4
    betas: tuple = (0.9, 0.95)
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    seed: int = 42
    compile: bool = False
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Logging / ckpt
    log_interval: int = 50
    ckpt_dir: str = "outputs/hrm_nlp"
    save_every: int = 500


def build_dataloaders(cfg: TrainConfig) -> Tuple[DataLoader, DataLoader, Dict[str, Any]]:
    """
    Build dataloaders either from local TextDataset (story1/2.txt) or from a HuggingFace dataset.
    """
    if cfg.hf_dataset and HF_DATASETS_AVAILABLE and hf_load_dataset is not None:
        # Lazy import transformers tokenizer here to keep dependencies local
        from transformers import GPT2Tokenizer  # type: ignore

        tokenizer = GPT2Tokenizer.from_pretrained(cfg.tokenizer_name)
        tokenizer.pad_token = tokenizer.eos_token

        # Load dataset (streaming optional)
        ds_train = hf_load_dataset(cfg.hf_dataset, split=cfg.hf_split_train, streaming=cfg.hf_streaming)
        # Try to get validation split, else sample from train
        try:
            ds_val = hf_load_dataset(cfg.hf_dataset, split=cfg.hf_split_val, streaming=cfg.hf_streaming)
        except Exception:
            ds_val = None

        # If using a map-style dataset (not streaming), we can shuffle it before iterating
        if not cfg.hf_streaming:
            ds_train = ds_train.shuffle(seed=cfg.seed)

        # Heuristic to find text field if not specified
        def pick_text_field(example):
            if cfg.hf_text_field and cfg.hf_text_field in example:
                return cfg.hf_text_field
            for k in ("text", "content", "article", "body"):
                if k in example:
                    return k
            # fallback to first string-like field
            for k, v in example.items():
                if isinstance(v, str):
                    return k
            raise KeyError("No suitable text field found; specify --hf_text_field")

        # Simple iterable dataset wrappers to tokenize on the fly
        class HFIterable(torch.utils.data.IterableDataset):
            def __init__(self, hf_ds, text_field_name):
                self.hf_ds = hf_ds
                self.text_field_name = text_field_name

            def __iter__(self):
                for ex in self.hf_ds:
                    txt = ex.get(self.text_field_name)
                    if not txt:
                        continue  # Skip examples with empty or null text

                    enc = tokenizer(
                        txt,
                        add_special_tokens=True,
                        padding="max_length",
                        max_length=cfg.max_seq_len,
                        truncation=True,
                        return_tensors="pt",
                    )
                    yield {
                        "input_ids": enc["input_ids"].squeeze(0),
                        "attention_mask": enc["attention_mask"].squeeze(0),
                    }

        # Determine text field by probing one example
        if cfg.hf_streaming:
            # For streaming datasets, take the first example by iter
            first_ex = next(iter(ds_train))
        else:
            first_ex = ds_train[0]
        text_field_name = pick_text_field(first_ex)

        train_ds = HFIterable(ds_train, text_field_name)
        if ds_val is None:
            # create a small eval slice from training (non-streaming only)
            if cfg.hf_streaming:
                ds_val = None
                valid_loader = DataLoader(train_ds, batch_size=cfg.batch_size, num_workers=0)
            else:
                # take first 2048 samples for quick val
                subset = ds_train.select(range(min(2048, len(ds_train))))
                valid_ds = HFIterable(subset, text_field_name)
                valid_loader = DataLoader(valid_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
        else:
            valid_ds = HFIterable(ds_val, text_field_name)
            valid_loader = DataLoader(valid_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

        # HFIterable is an IterableDataset, so shuffle must be False.
        # Shuffling for map-style datasets is handled by .shuffle() on the dataset object itself.
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
        vocab_size = len(tokenizer.get_vocab())
        meta = {"vocab_size": vocab_size, "seq_len": cfg.max_seq_len}
        return train_loader, valid_loader, meta

    # Fallback to local line-based dataset
    ds_cfg = TextDatasetConfig(dataset_path=cfg.data_path, tokenizer_name=cfg.tokenizer_name, max_seq_len=cfg.max_seq_len)
    train_ds = TextDataset(ds_cfg, split="train")
    valid_ds = TextDataset(ds_cfg, split="val")
    vocab_size = len(train_ds.tokenizer.get_vocab())

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0)
    valid_loader = DataLoader(valid_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
    meta = {"vocab_size": vocab_size, "seq_len": cfg.max_seq_len}
    return train_loader, valid_loader, meta


def build_model(cfg: TrainConfig, meta: Dict[str, Any]) -> nn.Module:
    model_cfg = dict(
        batch_size=cfg.batch_size,
        seq_len=meta["seq_len"],
        vocab_size=meta["vocab_size"],
        H_cycles=cfg.H_cycles,
        L_cycles=cfg.L_cycles,
        H_layers=cfg.H_layers,
        L_layers=cfg.L_layers,
        hidden_size=cfg.hidden_size,
        expansion=cfg.expansion,
        num_heads=cfg.num_heads,
        pos_encodings=cfg.pos_encodings,
        rms_norm_eps=1e-5,
        rope_theta=cfg.rope_theta,
        halt_max_steps=cfg.halt_max_steps,
        halt_exploration_prob=cfg.halt_exploration_prob,
        forward_dtype=cfg.forward_dtype,
    )
    model = HRM_NLP(model_cfg)
    return model


def evaluate(model: HRM_NLP, loader: DataLoader, device: str) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            # construct carry
            if isinstance(model.initial_carry(1), HRM_NLP_InnerCarry):
                carry = model.initial_carry(batch_size=batch["input_ids"].shape[0])
            else:
                carry = model.initial_carry(batch["input_ids"].shape[0])

            _, loss, _metrics = model(carry=carry, batch=batch)
            # loss is averaged over positions by cross_entropy default (mean)
            tokens = batch["input_ids"].numel()
            total_loss += loss.item() * tokens
            total_tokens += tokens

    avg_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(avg_loss)
    return {"eval/loss": avg_loss, "eval/perplexity": ppl}


def train(cfg: TrainConfig):
    torch.manual_seed(cfg.seed)
    os.makedirs(cfg.ckpt_dir, exist_ok=True)

    train_loader, valid_loader, meta = build_dataloaders(cfg)
    model = build_model(cfg, meta)
    model.to(cfg.device)

    if cfg.compile:
        try:
            model = torch.compile(model, dynamic=False)
        except Exception as e:
            print(f"Compile failed, continue without: {e}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay)

    step = 0
    for epoch in range(cfg.epochs):
        model.train()
        for batch in train_loader:
            step += 1
            # HF Iterable yields dict of tensors already; local dataset returns same
            batch = {k: (v.to(cfg.device) if torch.is_tensor(v) else torch.as_tensor(v).to(cfg.device)) for k, v in batch.items()}

            # Create carry per batch
            if isinstance(model.initial_carry(1), HRM_NLP_InnerCarry):
                carry = model.initial_carry(batch_size=batch["input_ids"].shape[0])
            else:
                carry = model.initial_carry(batch["input_ids"].shape[0])

            optimizer.zero_grad(set_to_none=True)
            _, loss, metrics = model(carry=carry, batch=batch)
            loss.backward()

            if cfg.grad_clip is not None and cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

            optimizer.step()

            if step % cfg.log_interval == 0:
                print(f"epoch={epoch} step={step} loss={metrics['loss']:.4f} ppl={metrics['perplexity']:.3f}")

            if step % cfg.save_every == 0:
                ckpt_path = os.path.join(cfg.ckpt_dir, f"model_step_{step}.pt")
                torch.save({"model": model.state_dict(), "meta": meta, "cfg": cfg.__dict__}, ckpt_path)
                print(f"Saved checkpoint to {ckpt_path}")

        # end epoch eval
        eval_metrics = evaluate(model, valid_loader, cfg.device)
        print(f"[eval] epoch={epoch} loss={eval_metrics['eval/loss']:.4f} ppl={eval_metrics['eval/perplexity']:.3f}")

    # final save
    ckpt_path = os.path.join(cfg.ckpt_dir, f"model_final.pt")
    torch.save({"model": model.state_dict(), "meta": meta, "cfg": cfg.__dict__}, ckpt_path)
    print(f"Saved final checkpoint to {ckpt_path}")


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser()
    # Data
    p.add_argument("--data_path", type=str, default="data")
    p.add_argument("--tokenizer_name", type=str, default="gpt2")
    p.add_argument("--max_seq_len", type=int, default=512)
    # HF dataset options
    p.add_argument("--hf_dataset", type=str, default=None, help='HuggingFace dataset id, e.g. "rumbleFTW/wikipedia-20220301-en-raw"')
    p.add_argument("--hf_split_train", type=str, default="train")
    p.add_argument("--hf_split_val", type=str, default="validation")
    p.add_argument("--hf_text_field", type=str, default=None)
    p.add_argument("--hf_streaming", action="store_true")
    # Model
    p.add_argument("--hidden_size", type=int, default=384)
    p.add_argument("--num_heads", type=int, default=6)
    p.add_argument("--expansion", type=float, default=2.0)
    p.add_argument("--H_layers", type=int, default=2)
    p.add_argument("--L_layers", type=int, default=2)
    p.add_argument("--H_cycles", type=int, default=2)
    p.add_argument("--L_cycles", type=int, default=2)
    p.add_argument("--pos_encodings", type=str, default="rope", choices=["rope", "learned"])
    p.add_argument("--rope_theta", type=float, default=10000.0)
    p.add_argument("--halt_max_steps", type=int, default=1)
    p.add_argument("--halt_exploration_prob", type=float, default=0.0)
    p.add_argument("--forward_dtype", type=str, default="bfloat16")
    # Train
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    # Logging/ckpt
    p.add_argument("--log_interval", type=int, default=50)
    p.add_argument("--ckpt_dir", type=str, default="outputs/hrm_nlp")
    p.add_argument("--save_every", type=int, default=500)

    args = p.parse_args()
    cfg = TrainConfig(
        data_path=args.data_path,
        tokenizer_name=args.tokenizer_name,
        max_seq_len=args.max_seq_len,
        hidden_size=args.hidden_size,
        hf_dataset=args.hf_dataset,
        hf_split_train=args.hf_split_train,
        hf_split_val=args.hf_split_val,
        hf_text_field=args.hf_text_field,
        hf_streaming=args.hf_streaming,
        num_heads=args.num_heads,
        expansion=args.expansion,
        H_layers=args.H_layers,
        L_layers=args.L_layers,
        H_cycles=args.H_cycles,
        L_cycles=args.L_cycles,
        pos_encodings=args.pos_encodings,
        rope_theta=args.rope_theta,
        halt_max_steps=args.halt_max_steps,
        halt_exploration_prob=args.halt_exploration_prob,
        forward_dtype=args.forward_dtype,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        seed=args.seed,
        compile=args.compile,
        device=args.device,
        log_interval=args.log_interval,
        ckpt_dir=args.ckpt_dir,
        save_every=args.save_every,
    )
    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    train(cfg)