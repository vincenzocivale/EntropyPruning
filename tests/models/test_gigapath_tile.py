"""Prov-GigaPath tile encoder through the existing Tile-EAF classes (tiny random ViT, CPU, no weights).

The tiny model copies the GigaPath tile architecture *family*: timm VisionTransformer, 1 CLS, 0 registers,
LayerScale, standard MLP, fused SDPA attention. Only the sizes are shrunk.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")
pytest.importorskip("peft")

from torchvision import transforms  # noqa: E402

from src.models import AttentionForecaster, ThunderBackboneAdapter  # noqa: E402
from src.models.gigapath_tile import GIGAPATH_TILE_CONTRACT, check_tile_contract  # noqa: E402
from src.models.online_tile_eaf import OnlineAttentionTeacher, PrunedLoRAEncoder  # noqa: E402
from src.wsi_pipeline.model_adapters import HookedViTTileTeacherAdapter  # noqa: E402

TINY = dict(img_size=32, patch_size=8, embed_dim=48, depth=4, num_heads=4, mlp_ratio=5.33334,
            init_values=1e-5, num_classes=0, global_pool="token", class_token=True, reg_tokens=0)
TINY_CONTRACT = {"embed_dim": 48, "n_blocks": 4, "num_heads": 4, "num_prefix_tokens": 1, "n_patches": 16,
                 "input_size": 32, "patch_size": 8}


def _tiny():
    torch.manual_seed(0)
    from timm.models.vision_transformer import VisionTransformer

    model = VisionTransformer(**TINY).eval()
    for block in model.blocks:  # make attention peaky enough to be non-uniform
        block.attn.qkv.weight.data.mul_(4.0)
    transform = transforms.Compose([transforms.Resize(36), transforms.CenterCrop(32), transforms.ToTensor()])
    return model, transform


def test_contract_constants_match_hf_config():
    # config.json of prov-gigapath/prov-gigapath@64f9e26: patch_size=16 (not 14), img 224, depth 40, 24 heads.
    assert GIGAPATH_TILE_CONTRACT["n_patches"] == (224 // 16) ** 2 == 196
    assert GIGAPATH_TILE_CONTRACT["num_prefix_tokens"] == 1


def test_tiny_contract_and_adapter():
    model, transform = _tiny()
    adapter = ThunderBackboneAdapter(model, transform=transform)
    assert check_tile_contract(adapter, expected=TINY_CONTRACT)["n_patches"] == 16
    with pytest.raises(AssertionError):
        check_tile_contract(adapter)  # real GigaPath contract must not match the tiny model


def _reference_final_attention(model, images):
    """The attention the model REALLY computes: non-fused path, softmax captured at attn_drop."""
    attn = model.blocks[-1].attn
    attn.fused_attn = False
    seen = {}
    handle = attn.attn_drop.register_forward_hook(lambda m, i, o: seen.setdefault("p", o.detach()))
    try:
        with torch.no_grad():
            model(images)
    finally:
        handle.remove()
        attn.fused_attn = True
    target = seen["p"][:, :, 0, 1:].mean(1)
    return target / target.sum(-1, keepdim=True)


def test_online_teacher_target_matches_real_attention_and_sums_to_one():
    model, transform = _tiny()
    adapter = ThunderBackboneAdapter(model, transform=transform)
    images = torch.randn(3, 3, 32, 32)
    teacher = OnlineAttentionTeacher(model, adapter, source_layer=2, target_layer=adapter.n_blocks - 1)
    source, target = teacher.extract(images)
    assert source.shape == (3, 16, 48) and target.shape == (3, 16)
    torch.testing.assert_close(target.sum(-1), torch.ones(3))
    torch.testing.assert_close(target, _reference_final_attention(model, images), atol=1e-5, rtol=1e-4)
    assert float(target.std()) > 1e-4  # not uniform


def test_offline_hooked_adapter_agrees_with_online_teacher():
    model, transform = _tiny()
    adapter = ThunderBackboneAdapter(model, transform=transform)
    images = torch.randn(2, 3, 32, 32)
    _, online = OnlineAttentionTeacher(model, adapter, 2, adapter.n_blocks - 1).extract(images)
    hooked = HookedViTTileTeacherAdapter(model, name="tiny_gigapath")
    out = hooked.extract_final(images)
    assert hooked.num_prefix_tokens == 1
    torch.testing.assert_close(out.final_attention.float(), online, atol=2e-3, rtol=2e-3)
    assert out.tile_embeddings.shape == (2, 48)


def test_pruned_lora_encoder_keeps_cls_and_topk():
    model, transform = _tiny()
    adapter = ThunderBackboneAdapter(model, transform=transform)
    with torch.no_grad():
        reference = model(torch.zeros(1, 3, 32, 32))
    forecaster = AttentionForecaster(embed_dim=48, hidden=16, n_heads=2, n_layers=1, dropout=0.0)
    encoder = PrunedLoRAEncoder(model, adapter, forecaster, prune_layer=2, keep_ratio=0.25, lora_r=2)
    seen = []
    handle = encoder.raw_backbone.blocks[3].register_forward_pre_hook(lambda m, a: seen.append(a[0].shape[1]))
    images = torch.randn(2, 3, 32, 32)
    out = encoder(images)
    handle.remove()
    assert out.shape == (2, 48) and seen == [1 + 4]  # CLS + round(16 * 0.25)
    out.sum().backward()
    trainable = encoder.trainable_state_dict()
    assert trainable and all("lora_" in name for name in trainable)
    # LoRA B is zero-initialised and the teacher path disables adapters: identical to the frozen encoder.
    torch.testing.assert_close(encoder.full_teacher_embedding(torch.zeros(1, 3, 32, 32)), reference, atol=1e-5, rtol=1e-5)
