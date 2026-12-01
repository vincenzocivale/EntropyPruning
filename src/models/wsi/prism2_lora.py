"""LoRA on the PRISM2 slide encoder's attention projections (plain torch; `peft` is not installed).

Wrapped modules (r, alpha; delta = alpha/r * B(A(dropout(x))), B zero-initialised so the model starts equal to frozen PRISM2):
  * perceiver.layers[0].xattn.xattn       q_proj, k_proj, v_proj, o_proj   (latents <- tiles cross-attention)
  * perceiver.layers[0].tf[0..5].mhsa.mha q, k, v (slices of the packed in_proj) and out_proj   (6 latent layers)
  * cls_pooler.xattn                      q_proj, k_proj, v_proj, o_proj   (1-query pooler cross-attention)
Everything else (latents, queries, LayerNorms, feed-forwards) stays frozen. The wrapped model is a normal
`Prism2SlideEncoder`: `get_base_embedding` includes the LoRA; `embed(...)` is the same function with gradients.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .prism2_encoder import Prism2SlideEncoder


class LoRADelta(nn.Module):
    def __init__(self, d_in: int, d_out: int, r: int, alpha: float, dropout: float):
        super().__init__()
        self.lora_A = nn.Parameter(torch.empty(r, d_in))
        self.lora_B = nn.Parameter(torch.zeros(d_out, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale, self.drop = alpha / r, nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.scale * F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base, self.delta = base, LoRADelta(base.in_features, base.out_features, r, alpha, dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + self.delta(x)


class LoRAMHA(nn.Module):
    """nn.MultiheadAttention (bias=False, batch_first, self-attention) with LoRA on q, k, v and out_proj."""

    def __init__(self, mha: nn.MultiheadAttention, r: int, alpha: float, dropout: float):
        super().__init__()
        d = mha.embed_dim
        self.mha, self.heads = mha, mha.num_heads
        self.dq, self.dk, self.dv = (LoRADelta(d, d, r, alpha, dropout) for _ in range(3))
        mha.out_proj = LoRALinear(mha.out_proj, r, alpha, dropout)

    def forward(self, x: Tensor, _k=None, _v=None, need_weights: bool = False):
        B, L, d = x.shape
        q, k, v = F.linear(x, self.mha.in_proj_weight).chunk(3, dim=-1)
        q, k, v = q + self.dq(x), k + self.dk(x), v + self.dv(x)
        q, k, v = (t.view(B, L, self.heads, d // self.heads).transpose(1, 2) for t in (q, k, v))
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L, d)
        return self.mha.out_proj(o), None


def apply_lora(enc: Prism2SlideEncoder, r: int = 8, alpha: float = 32, dropout: float = 0.05, seed: int = 42) -> Prism2SlideEncoder:
    """In place: freeze everything, wrap the attention projections listed in the module docstring. Returns `enc`."""
    for p in enc.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed)
    layer = enc.perceiver.layers[0]
    for xa in (layer["xattn"]["xattn"], enc.cls_pooler.xattn):
        for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(xa, n, LoRALinear(getattr(xa, n), r, alpha, dropout))
    for blk in layer["tf"]:
        blk["mhsa"].mha = LoRAMHA(blk["mhsa"].mha, r, alpha, dropout)
    for n, p in enc.named_parameters():
        p.requires_grad_("lora_" in n)
    return enc


def lora_state_dict(enc: nn.Module) -> dict[str, Tensor]:
    return {n: p.detach().cpu() for n, p in enc.named_parameters() if "lora_" in n}


def load_lora_state_dict(enc: nn.Module, state: dict[str, Tensor]) -> None:
    own = {n: p for n, p in enc.named_parameters() if "lora_" in n}
    if own.keys() != state.keys():
        raise KeyError(f"LoRA keys differ: missing {sorted(own.keys() - state.keys())[:3]}, extra {sorted(state.keys() - own.keys())[:3]}")
    with torch.no_grad():
        for n, p in own.items():
            p.copy_(state[n])


def embed(enc: Prism2SlideEncoder, tiles: Tensor) -> Tensor:
    """(B,N,1280) -> (B,2560): `get_base_embedding` with autograd (that method is wrapped in no_grad)."""
    return enc.get_base_embedding.__wrapped__(enc, tiles)
