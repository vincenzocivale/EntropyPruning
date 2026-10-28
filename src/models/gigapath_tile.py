"""Prov-GigaPath tile encoder in the existing Tile-EAF machinery (no new pruning code).

The tile encoder is a plain timm ``VisionTransformer`` (``hf-hub:prov-gigapath/prov-gigapath``,
architecture ``vit_giant_patch14_dinov2``), but its ``config.json`` overrides ``patch_size=16``. That
gives a ViT-g/16 at 224 px: 14x14 = 196 patch tokens + 1 CLS, no register tokens, 40 blocks,
24 heads x 64, width 1536, LayerScale (``init_values=1e-5``) and a standard GELU MLP. Its blocks expose
the standard timm ``Attention`` (``qkv``/``scale``/``num_heads``/``head_dim``/``q_norm``/``k_norm``,
fused SDPA when ``fused_attn``). Therefore, unchanged:

* ``OnlineAttentionTeacher._target_attention`` / ``HookedViTTileTeacherAdapter._make_final_attn_hook``
  recompute the CLS query row from ``qkv`` in a forward PRE-hook. The result is exact even though the
  real forward uses fused SDPA, which never materialises the attention.
* ``PrunedLoRAEncoder`` (prefix = 1) and its ``qkv/proj/fc1/fc2`` LoRA targets.
* THUNDER loads it as ``--model-name provgigapath``
  (``thunder.models.pretrained_models.get_prov_gigapath``). That loader needs
  ``$THUNDER_BASE_DATA_FOLDER/pretrained_ckpts/provgigapath/pytorch_model.bin``; see
  ``ensure_thunder_checkpoint``.

This module only adds the pinned loader, the contract check and the THUNDER checkpoint link.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch.nn as nn

GIGAPATH_TILE_HF = "hf-hub:prov-gigapath/prov-gigapath"
GIGAPATH_TILE_CONTRACT = {
    "embed_dim": 1536, "n_blocks": 40, "num_heads": 24, "num_prefix_tokens": 1, "n_patches": 196,
    "input_size": 224, "patch_size": 16,
}


def gigapath_tile_transform():
    """THUNDER ``get_prov_gigapath`` / GigaPath README transform: Resize 256 bicubic, CenterCrop 224, ImageNet norm."""
    from torchvision import transforms

    return transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def load_gigapath_tile_encoder(*, checkpoint: str | None = None, device: Any = "cpu"):
    """(model, transform): exactly THUNDER's construction (timm hub config, ``pretrained=False`` + strict state dict)."""
    import timm
    import torch

    from src.wsi_pipeline.wsi_models.gigapath_attention import gigapath_hf_file

    model = timm.create_model(GIGAPATH_TILE_HF, pretrained=False)
    path = checkpoint or gigapath_hf_file("pytorch_model.bin")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval(), gigapath_tile_transform()


def check_tile_contract(adapter: Any, *, expected: dict | None = None) -> dict:
    """Assert a ``ThunderBackboneAdapter`` matches GigaPath's tile geometry (or ``expected`` for tiny test models)."""
    expected = dict(GIGAPATH_TILE_CONTRACT if expected is None else expected)
    got = {
        "embed_dim": adapter.embed_dim,
        "n_blocks": adapter.n_blocks,
        "num_heads": adapter.get_attn_module(adapter.n_blocks - 1).num_heads,
        "num_prefix_tokens": adapter.num_prefix_tokens,
        "n_patches": adapter.n_patches,
    }
    if adapter.input_size is not None:
        got["input_size"] = adapter.input_size
    patch = getattr(adapter.model.patch_embed, "patch_size", None)
    got["patch_size"] = int(patch[0] if isinstance(patch, (tuple, list)) else patch)
    bad = {k: (got[k], v) for k, v in expected.items() if k in got and got[k] != v}
    if bad:
        raise AssertionError(f"GigaPath tile contract violated (got, expected): {bad}")
    attn = adapter.get_attn_module(adapter.n_blocks - 1)
    for name in ("qkv", "scale", "num_heads", "head_dim"):
        if not hasattr(attn, name):
            raise AssertionError(f"final attention lacks timm attribute {name!r}")
    return got


def ensure_thunder_checkpoint(*, link: bool = False) -> Path:
    """Path THUNDER's ``get_prov_gigapath`` reads; with ``link=True`` symlink it to the pinned HF blob."""
    from src.wsi_pipeline.wsi_models.gigapath_attention import gigapath_hf_file

    base = os.environ.get("THUNDER_BASE_DATA_FOLDER")
    if not base:
        raise RuntimeError("THUNDER_BASE_DATA_FOLDER is not set")
    target = Path(base) / "pretrained_ckpts" / "provgigapath" / "pytorch_model.bin"
    if not target.exists() and link:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(Path(gigapath_hf_file("pytorch_model.bin")).resolve())
    return target


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
