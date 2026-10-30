"""PRISM2 slide encoder (Perceiver resampler) without flash-attn, Phi-3 or transformers.

Paige's `modeling_prism2.py` (HF `paige-ai/Prism2` @450352d) only needs `flash_attn_varlen_func` in its
cross-attention. Here the same modules are re-declared (identical parameter names, so the checkpoint loads with
`strict=True`) and the varlen kernel is replaced by exact SDPA: keys of each slide are padded to a common length
and the padding is masked (no mask when all slides have the same length). Nothing of the Phi-3 decoder or
`img_projection` is loaded: `get_base_embedding` only needs `image_resampler.*`, which lives in shard 1/4.

Base embedding (`Prism2Model.get_base_embedding`) = `image_resampler(tiles, mask)['contrastive'][:, 0]`:
256 latents (6 latent-only blocks after one xattn block, `latent_norm`) -> 1-query xattn pooler
(`cls_pooler`: h = o_proj(xattn); h + mlp(h); LayerNorm) -> (B, 2560). Input: Virchow2 CLS tokens (1280-d)
of 224 px / 0.5 mpp foreground tiles.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

PRISM2_REVISION = "450352d0ddc6b42b21ce20794ce0fbefe6b5a47a"
_PREFIX = "image_resampler."


def cross_attention_sdpa(q: Tensor, k: Tensor, v: Tensor, key_mask: Tensor | None) -> Tensor:
    """q (B,Lq,H,d), k/v (B,Lk,Hkv,d), key_mask (B,Lk) bool True=real -> (B,Lq,H,d).

    Same semantics as `flash_attn_varlen_func(causal=False)` with GQA: query head h reads kv head h // (H/Hkv).
    """
    groups = q.shape[2] // k.shape[2]
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    if groups > 1:
        k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
    mask = None if key_mask is None or bool(key_mask.all()) else key_mask[:, None, None, :]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2)


class CrossAttention(nn.Module):
    def __init__(self, *, dim, context_dim, num_heads, num_kv_heads, x_norm=True):
        super().__init__()
        self.d_head, self.num_heads, self.num_kv_heads = dim // num_heads, num_heads, num_kv_heads
        self.x_norm = nn.LayerNorm(dim) if x_norm else nn.Identity()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(context_dim, num_kv_heads * self.d_head, bias=False)
        self.v_proj = nn.Linear(context_dim, num_kv_heads * self.d_head, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: Tensor, c: Tensor, attention_mask: Tensor) -> Tensor:
        B, Lq, _ = x.shape
        q = self.q_proj(self.x_norm(x)).view(B, Lq, self.num_heads, self.d_head)
        k = self.k_proj(c).view(B, -1, self.num_kv_heads, self.d_head)
        v = self.v_proj(c).view(B, -1, self.num_kv_heads, self.d_head)
        return self.o_proj(cross_attention_sdpa(q, k, v, attention_mask.bool()).reshape(B, Lq, -1))


class MHSA(nn.Module):
    def __init__(self, *, dim, num_heads):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mha = nn.MultiheadAttention(dim, num_heads, dropout=0.0, bias=False, batch_first=True)

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x)
        return self.mha(x, x, x, need_weights=False)[0]


class FeedForward(nn.Module):
    """Norm -> Linear -> GELU -> Linear (the 'gelu' activation of the released config)."""

    def __init__(self, *, dim, mult):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(nn.Linear(dim, dim * mult, bias=False), nn.GELU(),
                                 nn.Linear(dim * mult, dim, bias=False), nn.Dropout(0.0))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(self.norm(x))


class Perceiver(nn.Module):
    """perceiver_depth=1: one xattn block (latents <- tiles), then `transformer_depth` latent-only blocks."""

    def __init__(self, cfg: dict):
        super().__init__()
        dim = cfg["latent_dim"]
        self.latents = nn.Parameter(torch.randn(cfg["latent_seq"], dim))
        if cfg["perceiver_depth"] != 1:
            raise ValueError("only perceiver_depth=1 (released checkpoint) is implemented")
        mk = lambda: nn.ModuleDict({"mhsa": MHSA(dim=dim, num_heads=cfg["mhsa_heads"]), "ff": FeedForward(dim=dim, mult=cfg["mlp_mult"])})  # noqa: E731
        self.layers = nn.ModuleList([nn.ModuleDict({
            "xattn": nn.ModuleDict({
                "xattn": CrossAttention(dim=dim, context_dim=cfg["context_dim"], num_heads=cfg["xattn_heads"],
                                        num_kv_heads=cfg["xattn_kv_heads"]),
                "ff": FeedForward(dim=dim, mult=cfg["mlp_mult"])}),
            "tf": nn.ModuleList([mk() for _ in range(cfg["transformer_depth"])])})])

    def forward(self, c: Tensor, attention_mask: Tensor) -> Tensor:
        x = self.latents.unsqueeze(0).expand(c.shape[0], -1, -1)
        layer = self.layers[0]
        x = layer["xattn"]["xattn"](x, c, attention_mask) + x
        x = layer["xattn"]["ff"](x) + x
        for blk in layer["tf"]:
            x = blk["mhsa"](x) + x
            x = blk["ff"](x) + x
        return x


class AttentionPooler(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        dim = cfg["latent_dim"]
        self.queries = nn.Parameter(torch.randn(1, len(cfg["pooler_tokens"]), dim))
        # released code: the pooler uses xattn_heads for both heads and kv heads (no GQA)
        self.xattn = CrossAttention(dim=dim, context_dim=dim, num_heads=cfg["xattn_heads"],
                                    num_kv_heads=cfg["xattn_heads"], x_norm=False)
        self.mlp = FeedForward(dim=dim, mult=cfg["mlp_mult"])
        self.layer_norm = nn.LayerNorm(dim)

    def forward(self, context: Tensor) -> Tensor:
        B, C, _ = context.shape
        h = self.xattn(self.queries.expand(B, -1, -1), context, torch.ones(B, C, dtype=torch.bool, device=context.device))
        return self.layer_norm(h + self.mlp(h))


class Prism2SlideEncoder(nn.Module):
    """`image_resampler` of Prism2Model; parameter names equal the checkpoint's after stripping the prefix."""

    def __init__(self, cfg: dict):
        super().__init__()
        if cfg.get("pooler") != "xattn":
            raise ValueError("only pooler='xattn' is implemented")
        self.cfg = cfg
        self.cls_pooler = AttentionPooler(cfg)
        self.perceiver = Perceiver(cfg)
        self.latent_norm = nn.LayerNorm(cfg["latent_dim"])

    @torch.no_grad()
    def get_base_embedding(self, tile_embeddings: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """(B,N,1280) Virchow2 CLS tokens, (B,N) 1=real -> (B,2560) = official `get_base_embedding`."""
        if attention_mask is None:
            attention_mask = torch.ones(tile_embeddings.shape[:2], dtype=torch.bool, device=tile_embeddings.device)
        h = self.latent_norm(self.perceiver(tile_embeddings, attention_mask))
        return self.cls_pooler(h)[:, 0]  # pooler_tokens[0] == 'contrastive'


def find_snapshot(snapshot: str | os.PathLike | None = None) -> Path:
    if snapshot is None:
        hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub/models--paige-ai--Prism2/snapshots"
        snapshot = hub / PRISM2_REVISION
    snap = Path(snapshot)
    if not (snap / "config.json").is_file():
        raise FileNotFoundError(f"PRISM2 snapshot not found: {snap} (only shard 1/4 is needed)")
    return snap


def load_prism2_slide_encoder(snapshot=None, device="cpu", dtype=torch.float32) -> Prism2SlideEncoder:
    """Build the encoder and load `image_resampler.*` from shard 1 (the only shard read; lazy per tensor)."""
    from safetensors import safe_open

    snap = find_snapshot(snapshot)
    cfg = json.loads((snap / "config.json").read_text())
    index = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]
    keys = [k for k in index if k.startswith(_PREFIX)]
    shards = {index[k] for k in keys}
    if len(shards) != 1:
        raise RuntimeError(f"image_resampler.* expected in one shard, found {sorted(shards)}")
    model = Prism2SlideEncoder(cfg)
    with safe_open(str(snap / shards.pop()), framework="pt", device="cpu") as f:
        state = {k[len(_PREFIX):]: f.get_tensor(k) for k in keys}
    model.load_state_dict(state, strict=True)
    return model.to(device=device, dtype=dtype).eval()
