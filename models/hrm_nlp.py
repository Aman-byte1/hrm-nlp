from typing import Tuple, Dict, Optional
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from torch import nn
from pydantic import BaseModel

from models.common import trunc_normal_init_
from models.layers import rms_norm, SwiGLU, Attention, RotaryEmbedding, CosSin, CastedEmbedding, CastedLinear

@dataclass
class HRM_NLP_InnerCarry:
    z_H: torch.Tensor
    z_L: torch.Tensor

@dataclass
class HRM_NLP_Carry:
    inner_carry: HRM_NLP_InnerCarry
    steps: torch.Tensor
    halted: torch.Tensor
    current_data: Dict[str, torch.Tensor]

class HRM_NLP_Config(BaseModel):
    batch_size: int
    seq_len: int
    vocab_size: int
    H_cycles: int
    L_cycles: int
    H_layers: int
    L_layers: int
    hidden_size: int
    expansion: float
    num_heads: int
    pos_encodings: str
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    halt_max_steps: int
    halt_exploration_prob: float
    forward_dtype: str = "bfloat16"

class HRM_NLP_Block(nn.Module):
    def __init__(self, config: HRM_NLP_Config) -> None:
        super().__init__()
        self.self_attn = Attention(
            hidden_size=config.hidden_size,
            head_dim=config.hidden_size // config.num_heads,
            num_heads=config.num_heads,
            num_key_value_heads=config.num_heads,
            causal=True  # Causal attention for text generation
        )
        self.mlp = SwiGLU(hidden_size=config.hidden_size, expansion=config.expansion)
        self.norm_eps = config.rms_norm_eps

    def forward(self, cos_sin: CosSin, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = rms_norm(hidden_states + self.self_attn(cos_sin=cos_sin, hidden_states=hidden_states), variance_epsilon=self.norm_eps)
        hidden_states = rms_norm(hidden_states + self.mlp(hidden_states), variance_epsilon=self.norm_eps)
        return hidden_states

class HRM_NLP_ReasoningModule(nn.Module):
    def __init__(self, layers: list[HRM_NLP_Block]):
        super().__init__()
        self.layers = torch.nn.ModuleList(layers)

    def forward(self, hidden_states: torch.Tensor, input_injection: torch.Tensor, **kwargs) -> torch.Tensor:
        hidden_states = hidden_states + input_injection
        for layer in self.layers:
            hidden_states = layer(hidden_states=hidden_states, **kwargs)
        return hidden_states

class HRM_NLP_Inner(nn.Module):
    def __init__(self, config: HRM_NLP_Config) -> None:
        super().__init__()
        self.config = config
        self.forward_dtype = getattr(torch, self.config.forward_dtype)
        self.embed_scale = math.sqrt(self.config.hidden_size)
        embed_init_std = 1.0 / self.embed_scale
        self.embed_tokens = CastedEmbedding(self.config.vocab_size, self.config.hidden_size, init_std=embed_init_std, cast_to=self.forward_dtype)
        self.lm_head = CastedLinear(self.config.hidden_size, self.config.vocab_size, bias=False)
        self.q_head = CastedLinear(self.config.hidden_size, 2, bias=True)

        if self.config.pos_encodings == "rope":
            self.rotary_emb = RotaryEmbedding(dim=self.config.hidden_size // self.config.num_heads, max_position_embeddings=self.config.seq_len, base=self.config.rope_theta)
        elif self.config.pos_encodings == "learned":
            self.embed_pos = CastedEmbedding(self.config.seq_len, self.config.hidden_size, init_std=embed_init_std, cast_to=self.forward_dtype)
        else:
            raise NotImplementedError()

        self.H_level = HRM_NLP_ReasoningModule(layers=[HRM_NLP_Block(self.config) for _ in range(self.config.H_layers)])
        self.L_level = HRM_NLP_ReasoningModule(layers=[HRM_NLP_Block(self.config) for _ in range(self.config.L_layers)])
        
        self.H_init = nn.Parameter(trunc_normal_init_(torch.empty(self.config.hidden_size, dtype=self.forward_dtype), std=1))
        self.L_init = nn.Parameter(trunc_normal_init_(torch.empty(self.config.hidden_size, dtype=self.forward_dtype), std=1))

        with torch.no_grad():
            self.q_head.weight.zero_()
            self.q_head.bias.fill_(-5)

    def _input_embeddings(self, input_ids: torch.Tensor):
        embedding = self.embed_tokens(input_ids.to(torch.int32))
        if self.config.pos_encodings == "learned":
            embedding = 0.707106781 * (embedding + self.embed_pos.embedding_weight.to(self.forward_dtype))
        return self.embed_scale * embedding

    def empty_carry(self, batch_size: int):
        return HRM_NLP_InnerCarry(
            z_H=self.H_init.unsqueeze(0).unsqueeze(0).expand(batch_size, self.config.seq_len, -1),
            z_L=self.L_init.unsqueeze(0).unsqueeze(0).expand(batch_size, self.config.seq_len, -1),
        )

    def forward(self, carry: HRM_NLP_InnerCarry, batch: Dict[str, torch.Tensor]) -> Tuple[HRM_NLP_InnerCarry, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        seq_info = dict(cos_sin=self.rotary_emb() if hasattr(self, "rotary_emb") else None)
        input_embeddings = self._input_embeddings(batch["input_ids"])
        
        z_H, z_L = carry.z_H, carry.z_L
        with torch.no_grad():
            for _ in range(self.config.H_cycles):
                for _ in range(self.config.L_cycles -1):
                    z_L = self.L_level(z_L, z_H + input_embeddings, **seq_info)
                z_H = self.H_level(z_H, z_L, **seq_info)

        z_L = self.L_level(z_L, z_H + input_embeddings, **seq_info)
        z_H = self.H_level(z_H, z_L, **seq_info)

        new_carry = HRM_NLP_InnerCarry(z_H=z_H.detach(), z_L=z_L.detach())
        output = self.lm_head(z_H)
        q_logits = self.q_head(z_H[:, 0]).to(torch.float32)
        
        return new_carry, output, (q_logits[..., 0], q_logits[..., 1])

class HRM_NLP(nn.Module):
    def __init__(self, config_dict: dict):
        super().__init__()
        self.config = HRM_NLP_Config(**config_dict)
        self.inner = HRM_NLP_Inner(self.config)

    def initial_carry(self, batch_size: int):
        return self.inner.empty_carry(batch_size)

    def forward(self, carry: HRM_NLP_InnerCarry, batch: Dict[str, torch.Tensor]) -> Tuple[HRM_NLP_InnerCarry, torch.Tensor, Dict[str, torch.Tensor]]:
        new_carry, logits, (q_halt_logits, q_continue_logits) = self.inner(carry, batch)
        
        loss = F.cross_entropy(logits.view(-1, self.config.vocab_size), batch["input_ids"].view(-1))
        
        metrics = {
            "loss": loss.item(),
            "count": 1,
            "perplexity": math.exp(loss.item())
        }
        
        return new_carry, loss, metrics

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: Optional[int] = None) -> torch.Tensor:
        """
        Generate text from a prompt.
        """
        for _ in range(max_new_tokens):
            # forward the model to get the logits for the next token
            carry = self.initial_carry(batch_size=input_ids.shape[0])
            _, logits, _ = self.inner(carry, {"input_ids": input_ids})
            
            # get the logits of the last token
            logits = logits[:, -1, :]
            
            # optionally crop the logits to only the top k
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            
            # apply temperature
            logits = logits / temperature
            
            # sample from the distribution
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # append the new token to the sequence
            input_ids = torch.cat([input_ids, next_token], dim=1)
            
        return input_ids
