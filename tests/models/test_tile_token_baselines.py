"""CPU tests for the evaluation-only tile token baselines (src/models/tile/token_baselines.py).

A tiny random timm ViT (2 register tokens) stands in for the frozen tile FM; the tests check that the
shared-prefix multi-arm engine is numerically identical to the plain PrunedLoRAEncoder paths, and the
invariants of every reducer.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")
pytest.importorskip("peft")

from src.models import AttentionForecaster, ThunderBackboneAdapter  # noqa: E402
from src.models.online_tile_eaf import PrunedLoRAEncoder  # noqa: E402
from src.models.tile import token_baselines as tb  # noqa: E402


def _student(prune_layer: int = 1, keep: float = 0.25, reg_tokens: int = 2):
    torch.manual_seed(0)
    raw = timm.models.vision_transformer.VisionTransformer(
        img_size=64, patch_size=16, embed_dim=48, depth=4, num_heads=3, reg_tokens=reg_tokens, num_classes=0)
    raw.eval()
    adapter = ThunderBackboneAdapter(raw)
    forecaster = AttentionForecaster(embed_dim=48, hidden=16, n_heads=2, n_layers=1, dropout=0.0).eval()
    student = PrunedLoRAEncoder(raw, adapter, forecaster, prune_layer=prune_layer, keep_ratio=keep, lora_r=2)
    student.eval()
    return student


def _images(n: int = 3):
    torch.manual_seed(1)
    return torch.randn(n, 3, 64, 64)


def _randomize_lora(student):
    gen = torch.Generator().manual_seed(3)
    state = {}
    for name, p in student.named_parameters():
        if p.requires_grad:
            state[name] = torch.randn(p.shape, generator=gen) * 0.05
    return state


def test_full_arm_matches_frozen_teacher():
    student = _student()
    engine = tb.MultiArmTileEncoder(student, [tb.ArmSpec("full", "full")])
    images = _images()
    out = engine.forward_all(images)
    torch.testing.assert_close(out["full"].embedding, student.full_teacher_embedding(images))


@pytest.mark.parametrize("keep", [0.25, 0.5, 1.0])
def test_eaf_arm_equals_hooked_path_without_lora(keep):
    student = _student(keep=keep)
    engine = tb.MultiArmTileEncoder(student, [tb.ArmSpec("eaf", "eaf", keep_ratio=keep)])
    images = _images()
    out = engine.forward_all(images)
    student.backbone.disable_adapter_layers()
    try:
        reference = student(images)  # forecaster-guided pruning hook, LoRA disabled
    finally:
        student.backbone.enable_adapter_layers()
    torch.testing.assert_close(out["eaf"].embedding, reference)


def test_lora_arm_equals_student_forward():
    student = _student()
    state = _randomize_lora(student)
    engine = tb.MultiArmTileEncoder(student, [tb.ArmSpec("lora", "eaf_lora", keep_ratio=0.5, lora_key="s")],
                                    lora_states={"s": state})
    images = _images()
    out = engine.forward_all(images)
    student.load_trainable_state_dict(state)
    student.keep_ratio = 0.5
    torch.testing.assert_close(out["lora"].embedding, student(images))
    # the full arm must stay LoRA-free even after a LoRA state was loaded
    full = tb.MultiArmTileEncoder(student, [tb.ArmSpec("full", "full")]).forward_all(images)["full"].embedding
    torch.testing.assert_close(full, student.full_teacher_embedding(images))


def test_attention_statistics_match_explicit_softmax():
    student = _student()
    engine = tb.MultiArmTileEncoder(student, [tb.ArmSpec("full", "full")])
    _, stats = engine.capture_source(_images())
    block = engine.blocks[engine.prune_layer]
    # recompute from the block input
    captured = {}
    def grab(_module, inputs):
        captured["x"] = inputs[0]

    h = block.register_forward_pre_hook(grab)
    student.full_teacher_embedding(_images())
    h.remove()
    x = block.norm1(captured["x"])
    attn = block.attn
    B, T, C = x.shape
    qkv = attn.qkv(x).reshape(B, T, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    full_attn = ((q @ k.transpose(-2, -1)) * attn.scale).softmax(-1)
    torch.testing.assert_close(stats.cls_attn_heads, full_attn[:, :, 0, engine.prefix:], rtol=1e-5, atol=1e-6)
    assert stats.tokens.shape[1] == T
    torch.testing.assert_close(stats.ats_score.sum(-1), torch.ones(B))


def test_cls_topk_keeps_highest_attention_tokens():
    student = _student()
    engine = tb.MultiArmTileEncoder(student, [tb.ArmSpec("c", "cls_topk", keep_ratio=0.25)])
    _, stats = engine.capture_source(_images())
    tokens, bias, count = engine.reduce(engine.arms[0], stats)
    k = tb.keep_count(16, 0.25)
    assert bias is None and tokens.shape[1] == engine.prefix + k and torch.all(count == k)
    top = stats.cls_attn.topk(k, dim=-1).indices
    expected = torch.gather(stats.tokens[:, engine.prefix:], 1, top.unsqueeze(-1).expand(-1, -1, 48))
    torch.testing.assert_close(tokens[:, engine.prefix:], expected)


def test_random_arm_deterministic_and_seed_dependent():
    student = _student()
    arms = [tb.ArmSpec("r0", "random", keep_ratio=0.25, seed=0), tb.ArmSpec("r0b", "random", keep_ratio=0.25, seed=0),
            tb.ArmSpec("r1", "random", keep_ratio=0.25, seed=1)]
    engine = tb.MultiArmTileEncoder(student, arms)
    out1 = engine.forward_all(_images(), batch_index=5)
    out2 = engine.forward_all(_images(), batch_index=5)
    torch.testing.assert_close(out1["r0"].embedding, out2["r0"].embedding)
    torch.testing.assert_close(out1["r0"].embedding, out1["r0b"].embedding)
    assert not torch.allclose(out1["r0"].embedding, out1["r1"].embedding)


def test_evit_fused_token():
    patches = torch.randn(2, 10, 4)
    attn = torch.rand(2, 10)
    out = tb.evit_reduce(patches, attn, 3)
    assert out.shape == (2, 4, 4)
    order = attn.argsort(dim=-1, descending=True)
    for b in range(2):
        dropped = order[b, 3:]
        fused = (patches[b, dropped] * attn[b, dropped, None]).sum(0)
        torch.testing.assert_close(out[b, -1], fused)
        torch.testing.assert_close(out[b, :3], patches[b, order[b, :3]])


@pytest.mark.parametrize("n,k", [(16, 4), (16, 3), (784, 118), (7, 1)])
def test_tome_reduce_conserves_mass_and_size(n, k):
    torch.manual_seed(0)
    patches = torch.randn(2, n, 5, dtype=torch.float64)
    metric = torch.randn(2, n, 3, dtype=torch.float64)
    merged, size = tb.tome_reduce(patches, metric, k)
    assert merged.shape == (2, k, 5) and size.shape == (2, k)
    torch.testing.assert_close(size.sum(-1), torch.full((2,), float(n), dtype=size.dtype))
    torch.testing.assert_close((merged * size.unsqueeze(-1)).sum(1), patches.sum(1))


def test_ats_padding_is_inert():
    student = _student(keep=0.5)
    engine = tb.MultiArmTileEncoder(student, [tb.ArmSpec("a", "ats", keep_ratio=0.5)])
    images = _images(1)
    _, stats = engine.capture_source(images)
    tokens, bias, count = engine.reduce(engine.arms[0], stats)
    valid = bias[0] > -1.0
    assert int(count[0]) == int(valid[engine.prefix:].sum()) <= tb.keep_count(16, 0.5)
    with_padding = engine._run_reduced(images, tokens, bias)
    only_valid = engine._run_reduced(images, tokens[:, valid], None)
    torch.testing.assert_close(with_padding, only_valid, rtol=1e-4, atol=1e-5)


def test_zero_key_bias_is_identity():
    student = _student()
    engine = tb.MultiArmTileEncoder(student, [tb.ArmSpec("e", "eaf", keep_ratio=0.25)])
    images = _images()
    _, stats = engine.capture_source(images)
    tokens, _, _ = engine.reduce(engine.arms[0], stats)
    plain = engine._run_reduced(images, tokens, None)
    biased = engine._run_reduced(images, tokens, torch.zeros(tokens.shape[:2]))
    torch.testing.assert_close(plain, biased, rtol=1e-5, atol=1e-6)


def test_tome_proportional_attention_equals_duplicated_tokens():
    """A token of size s with bias log(s) attends exactly like s identical copies (ToMe's motivation)."""
    student = _student()
    engine = tb.MultiArmTileEncoder(student, [tb.ArmSpec("t", "tome", keep_ratio=0.25)])
    images = _images(1)
    _, stats = engine.capture_source(images)
    p = engine.prefix
    tokens = stats.tokens[:, : p + 4]
    sizes = torch.tensor([[1.0] * p + [1.0, 2.0, 1.0, 3.0]])
    merged = engine._run_reduced(images, tokens, sizes.log())
    reps = torch.tensor([1] * p + [1, 2, 1, 3])
    duplicated = engine._run_reduced(images, tokens.repeat_interleave(reps, dim=1), None)
    # only the CLS output (pooled embedding) is compared: it attends to keys identically in both cases
    torch.testing.assert_close(merged, duplicated, rtol=1e-4, atol=1e-5)


def test_arm_macs_monotone_and_full_matches_formula():
    student = _student()
    adapter = student.adapter
    full = tb.arm_macs(adapter, prune_layer=1, n_patches=16, patch_tokens_after=16, method="full")["gmacs"]
    eaf = tb.arm_macs(adapter, prune_layer=1, n_patches=16, patch_tokens_after=4, method="eaf",
                      forecaster=student.forecaster)
    rnd = tb.arm_macs(adapter, prune_layer=1, n_patches=16, patch_tokens_after=4, method="random")["gmacs"]
    assert rnd < full and eaf["gmacs"] > rnd and eaf["scorer_gmacs"] > 0
    T, D = 16 + adapter.num_prefix_tokens, 48
    expected = 16 * 3 * 16 * 16 * D + 4 * (T * 12 * D * D + 2 * T * T * D)
    assert abs(full * 1e9 - expected) / expected < 1e-9


def test_grouped_arms_match_ungrouped():
    student = _student(keep=0.25)
    arms = [tb.ArmSpec("r", "random", keep_ratio=0.25, seed=0), tb.ArmSpec("c", "cls_topk", keep_ratio=0.25),
            tb.ArmSpec("t", "tome", keep_ratio=0.25), tb.ArmSpec("e", "evit", keep_ratio=0.25),
            tb.ArmSpec("a", "ats", keep_ratio=0.25), tb.ArmSpec("f", "eaf", keep_ratio=0.25),
            tb.ArmSpec("f5", "eaf", keep_ratio=0.5)]
    images = _images()
    plain = tb.MultiArmTileEncoder(student, arms).forward_all(images, batch_index=3)
    grouped = tb.MultiArmTileEncoder(student, arms, group_arms=True, max_group_rows=9).forward_all(images, batch_index=3)
    assert list(grouped) == [a.name for a in arms]
    for arm in arms:
        torch.testing.assert_close(grouped[arm.name].embedding, plain[arm.name].embedding, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(grouped[arm.name].patch_tokens, plain[arm.name].patch_tokens)
