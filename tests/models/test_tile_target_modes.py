"""Opt-in Tile-EAF target variants of OnlineAttentionTeacher (default must equal the frozen recipe)."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")

from src.models import ThunderBackboneAdapter  # noqa: E402
from src.models.online_tile_eaf import OnlineAttentionTeacher  # noqa: E402


def _setup():
    torch.manual_seed(0)
    raw = timm.models.vision_transformer.VisionTransformer(
        img_size=64, patch_size=16, embed_dim=48, depth=3, num_heads=4, reg_tokens=2, num_classes=0).eval()
    adapter = ThunderBackboneAdapter(raw)
    return raw, adapter, torch.randn(2, 3, 64, 64)


def _final_attention(raw, adapter, images):
    block = adapter.get_blocks()[-1]
    store = {}

    def hook(module, inputs):
        x = inputs[0]
        B, T, C = x.shape
        q, k, _ = module.qkv(x).reshape(B, T, 3, module.num_heads, module.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        store["a"] = ((q @ k.transpose(-2, -1)) * module.scale).softmax(-1)[:, :, 0]

    h = block.attn.register_forward_pre_hook(hook)
    raw.forward_features(images)
    h.remove()
    return store["a"]


def test_default_target_is_unchanged_head_mean():
    raw, adapter, images = _setup()
    _, target = OnlineAttentionTeacher(raw, adapter, 1, 2).extract(images)
    a = _final_attention(raw, adapter, images)[:, :, adapter.num_prefix_tokens:]
    ref = a.mean(1)
    torch.testing.assert_close(target, ref / ref.sum(-1, keepdim=True))


def test_patchnorm_and_head_subset():
    raw, adapter, images = _setup()
    a = _final_attention(raw, adapter, images)[:, :, adapter.num_prefix_tokens:]
    _, t_pn = OnlineAttentionTeacher(raw, adapter, 1, 2, target_mode="head_mean_patchnorm").extract(images)
    ref = (a / a.sum(-1, keepdim=True)).mean(1)
    torch.testing.assert_close(t_pn, ref / ref.sum(-1, keepdim=True))
    _, t_sub = OnlineAttentionTeacher(raw, adapter, 1, 2, target_heads=[1, 3]).extract(images)
    ref = a[:, [1, 3]].mean(1)
    torch.testing.assert_close(t_sub, ref / ref.sum(-1, keepdim=True))
    with pytest.raises(ValueError):
        OnlineAttentionTeacher(raw, adapter, 1, 2, target_mode="bogus")
