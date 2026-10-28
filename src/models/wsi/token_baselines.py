"""Training-free EAF ablations inside frozen TITAN (docs/wsi_baselines.md, "EAF ablations").

Same placement as WSI-EAF (``pruned_titan.py``): blocks ``0..layer`` run dense, the token set is pruned once on
block ``layer``'s output to ``max(1, round(keep_ratio * n_patches))`` patch tokens (+ CLS, never pruned), blocks
``layer+1..`` run on the kept set. No LoRA, no training, vanilla frozen TITAN weights. Only the scorer differs from
WSI-EAF's forecaster:

  cls_topk   top-k by block-``layer`` CLS-row attention, head-averaged (EViT selection / FastV recipe, CLS query)
  rand_tok   uniform random subset (seeded)

Both reuse ``_make_pruned_blocks_forward`` (ALiBi bias re-sliced, exact).
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn

from src.models.wsi.pruned_titan import _find_block_list, _make_pruned_blocks_forward
from src.wsi_pipeline.patch_geometry import titan_patch_size_lv0

METHODS = ("cls_topk", "rand_tok")
REFERENCES = {
    "cls_topk": {"paper": "Liang et al., EViT, ICLR 2022 (selection only); Chen et al., FastV, ECCV 2024 (recipe)",
                 "repo": "https://github.com/youweiliang/evit", "commit": "5ca95a7cf4a8637193284895c5bc0dd9dc365982",
                 "license": "Apache-2.0"},
    "rand_tok": {"paper": "uniform random token subset (null control)", "repo": None},
}


def _q_k(qkv: torch.Tensor, attn: nn.Module):
    b, t, _ = qkv.shape
    q, k, _v = qkv.reshape(b, t, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    return attn.q_norm(q), attn.k_norm(k)


def cls_attention(qkv: torch.Tensor, attn: nn.Module, bias: torch.Tensor) -> torch.Tensor:
    """Block's own CLS-row attention over patches, softmax over all keys then head mean (EViT): [B, T-1]."""
    q, k = _q_k(qkv, attn)
    logits = (q[:, :, :1].float() @ k.float().transpose(-2, -1)) * attn.scale + bias[:, :, :1].float()
    return logits.softmax(-1).mean(1)[:, 0, 1:]


class TokenBaselineTitan(nn.Module):
    """Frozen vanilla TITAN with one training-free token-pruning step after block ``layer``.

    ``forward(tile_embeddings[N,768], coords[N,2]) -> [768]`` (same call/convention as ``PrunedLoRATitanEncoder``)."""

    def __init__(self, titan_model: nn.Module, method: str, *, layer: int, keep_ratio: float,
                 patch_size_level0: int | None = None, seed: int = 0) -> None:
        super().__init__()
        if method not in METHODS:
            raise ValueError(f"unknown token baseline {method!r}; allowed {METHODS}")
        if not 0.0 < keep_ratio <= 1.0:
            raise ValueError("keep_ratio must be in (0, 1]")
        self.titan, self.method, self.layer, self.keep_ratio = titan_model, method, int(layer), float(keep_ratio)
        # None = per-slide lattice step (patch_geometry.titan_patch_size_lv0), as for Full TITAN and WSI-EAF
        self.patch_size_level0 = None if patch_size_level0 is None else int(patch_size_level0)
        self.seed = int(seed)
        self.blocks = _find_block_list(titan_model.vision_encoder)
        if not 0 <= self.layer < len(self.blocks) - 1:
            raise ValueError(f"layer={layer} must leave at least one block after it ({len(self.blocks)} blocks)")
        self.last_tokens_kept: int | None = None  # patch tokens kept after pruning

    def _scorer(self, cap: dict):
        if self.method == "cls_topk":
            return lambda patches: cls_attention(cap["qkv"], self.blocks[self.layer].attn, cap["bias"])
        g = torch.Generator().manual_seed(self.seed)  # rand_tok
        return lambda patches: torch.rand(patches.shape[:2], generator=g).to(patches.device)

    @contextmanager
    def _context(self, state: dict):
        ve = self.titan.vision_encoder
        cap: dict = {}
        hooks = [self.blocks[self.layer].attn.qkv.register_forward_hook(lambda m, i, o: cap.update(qkv=o)),
                 self.blocks[self.layer].register_forward_hook(lambda m, i, o: cap.update(bias=i[1]))]
        original = ve.blocks.forward

        def record(indices, n_patches):
            state["kept"] = int(indices.shape[1])

        ve.blocks.forward = _make_pruned_blocks_forward(
            self.blocks, prune_layer=self.layer, forecaster=self._scorer(cap), forecaster_needs_coords=False,
            token_coords=None, keep_ratio=self.keep_ratio, num_prefix_tokens=1, selection_callback=record)
        try:
            yield
        finally:
            ve.blocks.forward = original
            for h in hooks:
                h.remove()

    def forward(self, tile_embeddings: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        state: dict = {}
        with torch.no_grad(), self._context(state):
            psl0 = self.patch_size_level0 or titan_patch_size_lv0(coords.squeeze(0) if coords.ndim == 3 else coords)
            emb = self.titan.encode_slide_from_patch_features(tile_embeddings, coords, psl0)
        self.last_tokens_kept = state.get("kept")
        return emb.reshape(-1)


def wsi_eaf_prune_geometry(eaf_wsi_root) -> dict:
    """Prune block + keep ratio of the frozen WSI-EAF ``src01_keep15`` checkpoint (``eaf_final``), never hardcoded."""
    from pathlib import Path

    from src.wsi_pipeline.efficiency import resolve_representation_arm, verify_checkpoint

    arm = resolve_representation_arm("eaf_final", eaf_wsi_root=Path(eaf_wsi_root))
    ckpt = Path(arm.wsi_eaf_checkpoint)
    sha = verify_checkpoint(ckpt, arm.wsi_eaf_checkpoint_sha256)
    args = torch.load(ckpt, map_location="cpu", weights_only=False)["args"]
    layer = args.get("prune_layer")
    if layer is None:  # PrunedLoRATitanEncoder falls back to the forecaster's source layer (checkpoints.py)
        layer = torch.load(args["forecaster_checkpoint"], map_location="cpu", weights_only=False)["args"]["titan_hidden_layer"]
    return {"layer": int(layer), "keep_ratio": float(args["keep_ratio"]), "wsi_eaf_checkpoint": str(ckpt),
            "wsi_eaf_checkpoint_sha256": sha, "forecaster_checkpoint": str(args.get("forecaster_checkpoint"))}
