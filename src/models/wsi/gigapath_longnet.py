"""Exact, hookable re-implementation of the Prov-GigaPath LongNet slide-encoder forward.

Prov-GigaPath's slide encoder (``gigapath.slide_encoder.LongNetViT``, architecture
``gigapath_slide_enc12l768d``) is a 12-layer, 768-d, 16-head LongNet whose
self-attention is *dilated* (``torchscale.component.dilated_attention.DilatedAttention``).
Each layer runs one attention "branch" per ``(segment_length, dilated_ratio)`` pair:

* the token sequence (CLS at position 0, then tiles in *input order*) is cut into
  segments of ``min(segment_length, seq_len)`` tokens;
* inside a segment the heads are split into ``dilated_ratio`` groups, and head group
  ``r`` only sees the positions ``p`` with ``p % dilated_ratio == r``;
* the per-branch softmax outputs are merged with weights ``softmax_b(lse_b)``.

The LSE-weighted merge is algebraically identical to ONE softmax over the multiset
union of the keys each (query, head) sees across branches. For the CLS query (position
0, segment 0, head group 0 of every branch) the effective final-layer attention of head
``h`` on token ``j`` is therefore exactly::

    p_h(j) = m_h(j) * exp(s_h(j)) / sum_j' m_h(j') * exp(s_h(j'))

where ``s_h(j)`` is the scaled q.k logit and ``m_h(j)`` is the number of branches in
which head ``h``'s CLS query sees key ``j`` (``cls_key_multiplicity``). This module
computes it from the CLS query only (O(N) memory), together with the "dense-equivalent"
distribution (same logits, ``m == 1`` for every token) used as the WSI-EAF target -- see
``docs/gigapath_chain.md`` for why.

``run_longnet_vit`` re-implements ``LongNetViT.forward`` + ``Encoder.forward`` (the
default ``all_layer_embed=False`` path) with three optional extras in one pass:
hidden-state capture, final-layer CLS attention capture and forecaster-guided token
pruning after a given layer. With no pruning it is numerically identical to
``model(x, coords)[0]`` (tested). Every assumption about the torchscale config that
the re-implementation relies on is asserted (``check_longnet_contract``).

No GigaPath weights or ``flash_attn`` are needed: ``install_exact_attention_kernel``
installs an exact (non-approximate) stand-in for ``flash_attn_func`` that returns the
same ``(out, lse)`` pair (memory-efficient SDPA kernel on CUDA, chunked softmax on CPU).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import torch
import torch.nn as nn

#: GigaPath's own grid unit: ``LongNetViT.coords_to_pos`` floor-divides coords by this.
GIGAPATH_TILE_PX = 256
#: Readouts: ``encoder_out`` = ``model(x, coords)[0]`` (CLS of norm(encoder.layer_norm(x)));
#: ``last_layer_embed`` = official ``pipeline.run_inference_with_slide_encoder(...)['last_layer_embed']``
#: (``all_layer_embed=True``: CLS of norm(x), WITHOUT the encoder's final layer_norm).
READOUTS = ("encoder_out", "last_layer_embed")

Scorer = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


# ---------------------------------------------------------------------------
# flash_attn stand-in
# ---------------------------------------------------------------------------


def exact_attn_lse(q, k, v, dropout=0.0, bias=None, softmax_scale=None, is_causal=False):
    """Exact replacement for torchscale's ``flash_attn_func``: q/k/v ``[B,L,H,D]`` -> (out ``[B,L,H,D]``, lse ``[B,H,L]``).

    CUDA: ``aten._scaled_dot_product_efficient_attention(compute_log_sumexp=True)`` (exact softmax,
    O(L) memory, differentiable w.r.t. the output). CPU: explicit softmax in query chunks.
    """
    if bias is not None or is_causal:
        raise NotImplementedError("GigaPath's encoder never passes an attention bias or a causal mask")
    if dropout:
        raise NotImplementedError("attention dropout > 0 is not supported by the exact stand-in")
    qh, kh, vh = (t.transpose(1, 2) for t in (q, k, v))  # [B,H,L,D]
    scale = softmax_scale if softmax_scale is not None else qh.shape[-1] ** -0.5
    if qh.is_cuda:
        out, lse, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
            qh.contiguous(), kh.contiguous(), vh.contiguous(), None, True, 0.0, False, scale=scale
        )
        return out.transpose(1, 2), lse[..., : qh.shape[2]].float()
    outs, lses = [], []
    for start in range(0, qh.shape[2], 1024):
        s = (qh[:, :, start : start + 1024].float() @ kh.float().transpose(-1, -2)) * scale
        lses.append(s.logsumexp(-1))
        outs.append(s.softmax(-1) @ vh.float())
    return torch.cat(outs, 2).transpose(1, 2).to(q.dtype), torch.cat(lses, -1)


def install_exact_attention_kernel() -> str:
    """Put the vendored torchscale on ``sys.path`` and fill ``flash_attn_func`` if flash_attn is absent.

    Returns the kernel name actually in use. Never replaces a real flash_attn installation.
    """
    import gigapath.slide_encoder  # noqa: F401  (side effect: vendored torchscale importable as `torchscale`)
    from torchscale.component import multihead_attention as mha

    if mha.flash_attn_func is None:
        mha.flash_attn_func = exact_attn_lse
    fn = mha.flash_attn_func
    if fn is exact_attn_lse:
        return "exact_attn_lse (aten efficient SDPA on CUDA / explicit softmax on CPU)"
    return f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__name__', '?')}"


# ---------------------------------------------------------------------------
# Dilated-attention geometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LongNetGeometry:
    segment_lengths: tuple[int, ...]
    dilated_ratios: tuple[int, ...]
    num_heads: int
    head_dim: int


def longnet_geometry(model: nn.Module) -> LongNetGeometry:
    """Read segment lengths / dilation ratios / heads from a ``LongNetViT`` (or its encoder)."""
    encoder = getattr(model, "encoder", model)
    args = encoder.args
    attn = encoder.layers[0].self_attn
    return LongNetGeometry(
        segment_lengths=tuple(int(x) for x in args.segment_length),
        dilated_ratios=tuple(int(x) for x in args.dilated_ratio),
        num_heads=int(attn.num_heads),
        head_dim=int(attn.head_dim),
    )


def cls_key_multiplicity(seq_len: int, geometry: LongNetGeometry, *, device=None) -> torch.Tensor:
    """``m[h, j]`` = number of dilated branches in which head ``h``'s CLS query (position 0) sees token ``j``.

    Mirrors ``DilatedAttention.gathering``/``dense_to_sparse`` exactly: per branch the effective
    segment is ``min(sl, seq_len)`` (so CLS's segment 0 never contains padding), heads are padded to a
    multiple of ``dr`` and split into ``dr`` contiguous groups of ``ceil(H/dr)`` heads, and group 0
    (the only one containing position 0) sees positions ``p < sl_eff`` with ``p % dr == 0``.
    """
    positions = torch.arange(seq_len, device=device)
    heads = torch.arange(geometry.num_heads, device=device)
    m = torch.zeros(geometry.num_heads, seq_len, device=device)
    for sl, dr in zip(geometry.segment_lengths, geometry.dilated_ratios):
        sl_eff = min(int(sl), seq_len)
        group_size = math.ceil(geometry.num_heads / dr)
        head_ok = (heads < group_size).float()[:, None]
        key_ok = ((positions < sl_eff) & (positions % dr == 0)).float()[None, :]
        m += head_ok * key_ok
    return m


def cls_attention_from_layer_input(self_attn: nn.Module, x_normed: torch.Tensor, geometry: LongNetGeometry) -> dict[str, torch.Tensor]:
    """Final-layer CLS->token attention, from the (already layer-normed) input of ``self_attn``.

    Returns ``{"dilated_effective": [B,H,L], "dense_equiv": [B,H,L]}`` (probabilities over ALL L tokens,
    CLS column included; each row sums to 1). ``dilated_effective`` is what the model really computes;
    ``dense_equiv`` uses the same logits with every token visible.
    """
    batch, seq_len, _ = x_normed.shape
    h, d = geometry.num_heads, geometry.head_dim
    q = self_attn.q_proj(x_normed[:, :1]).view(batch, 1, h, d).float()
    k = self_attn.k_proj(x_normed).view(batch, seq_len, h, d).float()
    logits = torch.einsum("bqhd,blhd->bhl", q, k) * (d ** -0.5)  # [B,H,L]
    m = cls_key_multiplicity(seq_len, geometry, device=logits.device)
    effective = (logits + torch.log(m)[None]).softmax(-1)  # log(0) = -inf -> exactly 0
    return {"dilated_effective": effective, "dense_equiv": logits.softmax(-1)}


# ---------------------------------------------------------------------------
# Forward re-implementation
# ---------------------------------------------------------------------------


def check_longnet_contract(model: nn.Module) -> None:
    """Fail loudly if the installed GigaPath/torchscale deviates from what ``run_longnet_vit`` re-implements."""
    encoder = model.encoder
    args = encoder.args
    problems = []
    if getattr(model, "global_pool", None) not in (False, True):
        problems.append("LongNetViT.global_pool missing")
    if encoder.embed_scale != 1.0:
        problems.append(f"embed_scale={encoder.embed_scale}")
    for name in ("embed_positions", "layernorm_embedding", "relative_position", "output_projection"):
        if getattr(encoder, name, None) is not None:
            problems.append(f"encoder.{name} is set")
    if not args.flash_attention:
        problems.append("flash_attention=False (dilated attention asserts it)")
    if args.multiway or args.moe_freq or args.xpos_rel_pos or args.deepnorm:
        problems.append("multiway/moe/xpos/deepnorm enabled")
    if not args.encoder_normalize_before:
        problems.append("post-norm encoder")
    if args.attention_dropout:
        problems.append(f"attention_dropout={args.attention_dropout}")
    if len(args.segment_length) != len(args.dilated_ratio):
        problems.append("segment_length / dilated_ratio length mismatch")
    if problems:
        raise RuntimeError("Unsupported LongNet configuration for the EAF re-implementation: " + "; ".join(problems))


def to_gigapath_coords(coords_level0: torch.Tensor, tile_px_level0: float) -> torch.Tensor:
    """Level-0 xy -> GigaPath's 20x-pixel xy, so ``floor(xy / 256)`` is the native 256 px tile index.

    ``tile_px_level0`` is the level-0 size of one *GigaPath* tile (256 px at 0.5 mpp, i.e. 256 on a
    20x scan, 512 on a 40x scan). Same convention as ``baseline_external.slide_embed_fn``.
    """
    return coords_level0[..., :2].float() * (GIGAPATH_TILE_PX / float(tile_px_level0))


@dataclass
class LongNetRun:
    embedding: torch.Tensor  # [B, D] slide embedding (readout)
    hidden: dict[int, torch.Tensor] = field(default_factory=dict)  # layer -> [B, N_tiles, D], input order
    cls_attention: dict[str, torch.Tensor] = field(default_factory=dict)  # name -> [B, H, N_tiles] (CLS col dropped)
    kept_index: torch.Tensor | None = None  # [B, K] input-row indices surviving pruning


def _embed(model: nn.Module, tile_embeddings: torch.Tensor, coords20: torch.Tensor) -> torch.Tensor:
    x = model.patch_embed(tile_embeddings)
    pos = model.coords_to_pos(coords20, model.tile_size)
    if int(pos.max()) >= model.pos_embed.shape[1] or int(pos.min()) < 1:
        raise ValueError(
            f"coords outside GigaPath's {model.slide_ngrids}x{model.slide_ngrids} grid of {model.tile_size}px tiles "
            "(pass 20x-pixel coords, see to_gigapath_coords)"
        )
    grid = torch.floor(coords20 / model.tile_size)
    if int(grid.max()) >= model.slide_ngrids:
        raise ValueError("tile grid index >= slide_ngrids: coords_to_pos would alias rows")
    x = x + model.pos_embed[:, pos, :].squeeze(0)
    cls = (model.cls_token + model.pos_embed[:, :1, :]).expand(x.shape[0], -1, -1)
    return torch.cat((cls, x), dim=1)


def run_longnet_vit(
    model: nn.Module,
    tile_embeddings: torch.Tensor,
    coords20: torch.Tensor,
    *,
    readout: str = "encoder_out",
    hidden_layers: Sequence[int] = (),
    capture_cls_attention: bool = False,
    prune_layer: int | None = None,
    keep_ratio: float | None = None,
    scorer: Scorer | None = None,
    preserve_order: bool = True,
) -> LongNetRun:
    """One LongNetViT forward with optional hidden capture, final CLS attention and pruning.

    ``tile_embeddings``: ``[B,N,in_chans]``; ``coords20``: ``[B,N,2]`` GigaPath 20x-pixel coords.
    ``hidden_layers``: 0-based layer indices (negative allowed) whose OUTPUT tile tokens are returned
    (captured before any pruning at that layer, so the pruning layer's own hidden state is the
    forecaster's input). ``prune_layer``: after this layer, keep ``round(N*keep_ratio)`` tile tokens with
    the highest ``scorer(tile_hidden [B,N,D], coords20 [B,N,2])``; CLS always kept. ``preserve_order``
    re-sorts the kept tokens by input position (LongNet's dilation depends on sequence position).
    """
    if readout not in READOUTS:
        raise ValueError(f"readout must be one of {READOUTS}")
    encoder = model.encoder
    n_layers = len(encoder.layers)
    wanted = {layer + n_layers if layer < 0 else layer for layer in hidden_layers}
    if any(not 0 <= layer < n_layers for layer in wanted):
        raise IndexError(f"hidden_layers {tuple(hidden_layers)} out of range for {n_layers} layers")
    if prune_layer is not None:
        if not 0 <= prune_layer < n_layers - 1:
            raise ValueError(f"prune_layer={prune_layer} must leave at least one layer after it")
        if scorer is None or keep_ratio is None or not 0.0 < keep_ratio <= 1.0:
            raise ValueError("pruning needs a scorer and keep_ratio in (0, 1]")
    geometry = longnet_geometry(model) if capture_cls_attention else None

    x = _embed(model, tile_embeddings, coords20)
    x, _ = encoder.forward_embedding(None, x, None)  # embed_scale=1, no positions/LN; dropout
    padding = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
    run = LongNetRun(embedding=x.new_empty(0))
    for idx, layer in enumerate(encoder.layers):
        if capture_cls_attention and idx == n_layers - 1:
            attn = cls_attention_from_layer_input(layer.self_attn, layer.self_attn_layer_norm(x), geometry)
            run.cls_attention = {name: value[:, :, 1:] for name, value in attn.items()}
        x, _ = layer(x, encoder_padding_mask=padding, attn_mask=None, rel_pos=None)
        if idx in wanted:
            run.hidden[idx] = x[:, 1:]
        if idx == prune_layer:
            tiles = x[:, 1:]
            keep = max(1, int(round(tiles.shape[1] * keep_ratio)))
            with torch.no_grad():
                scores = scorer(tiles, coords20)
                index = scores.topk(keep, dim=-1).indices
                if preserve_order:
                    index = index.sort(dim=-1).values
            run.kept_index = index
            kept = torch.gather(tiles, 1, index.unsqueeze(-1).expand(-1, -1, tiles.shape[-1]))
            x = torch.cat((x[:, :1], kept), dim=1)
            padding = padding[:, : x.shape[1]]
    if readout == "encoder_out" and encoder.layer_norm is not None:
        x = encoder.layer_norm(x)
    if model.global_pool:
        run.embedding = model.norm(x[:, 1:].mean(dim=1))
    else:
        run.embedding = model.norm(x)[:, 0]
    return run
