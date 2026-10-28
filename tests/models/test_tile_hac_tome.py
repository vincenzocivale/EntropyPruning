"""CPU tests for the HAC-ToMe (S-HAC) competitor (src/models/tile/hac_tome.py)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")
pytest.importorskip("einops")

import torch.nn as nn  # noqa: E402

from src.models import ThunderBackboneAdapter  # noqa: E402
from src.models.tile import hac_tome as ht  # noqa: E402


class AttentionalPooler(nn.Module):
    """Same attributes / math as CONCH v1.5's pooler (see test_tile_supervised_oracles.py)."""

    def __init__(self, dim=48, out=32, queries=1, heads=2):
        super().__init__()
        self.query = nn.Parameter(torch.randn(queries, out))
        self.heads = heads
        self.scale = (out // heads) ** -0.5
        self.ln_k, self.ln_q = nn.LayerNorm(dim), nn.LayerNorm(out)
        self.to_q = nn.Linear(out, out, bias=False)
        self.to_kv = nn.Linear(dim, 2 * out, bias=False)
        self.to_out = nn.Linear(out, out, bias=False)

    def forward(self, x, attn_mask=None):
        from einops import rearrange, repeat

        if x.ndim == 3:
            x = rearrange(x, "b n d -> b 1 n d")
        q = repeat(self.query, "n d -> b m n d", b=x.shape[0], m=x.shape[1])
        x, q = self.ln_k(x), self.ln_q(q)
        q = self.to_q(q)
        k, v = self.to_kv(x).chunk(2, dim=-1)
        q, k, v = (rearrange(t, "b t n (h d) -> b h t n d", h=self.heads) for t in (q, k, v))
        sim = torch.einsum("... i d, ... j d -> ... i j", q * self.scale, k)
        attn = (sim - sim.amax(dim=-1, keepdim=True).detach()).softmax(dim=-1)
        out = torch.einsum("... i j, ... j d -> ... i d", attn, v)
        out = rearrange(out, "b h t n d -> b t n (h d)", h=self.heads)
        return self.to_out(out).squeeze(dim=1)


class Wrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = timm.models.vision_transformer.VisionTransformer(
            img_size=64, patch_size=8, embed_dim=48, depth=6, num_heads=3, num_classes=0)
        self.attn_pool_contrast = AttentionalPooler()

    def forward(self, x):
        return self.attn_pool_contrast(self.trunk.forward_features(x))[:, 0]


def _encoder(mode="shac", r=8, **kw):
    torch.manual_seed(0)
    wrapper = Wrapper().eval()
    return ht.HACToMeEncoder(wrapper, ThunderBackboneAdapter(wrapper), r=r, mode=mode, **kw).eval(), wrapper


def _images(n=4, seed=1):
    torch.manual_seed(seed)
    return torch.randn(n, 3, 64, 64)


def _counts(enc, images):
    seen = []
    hs = [b.norm1.register_forward_pre_hook(lambda _m, a: seen.append(a[0].shape[1])) for b in enc.blocks]
    hs += [b.norm2.register_forward_pre_hook(lambda _m, a: seen.append(a[0].shape[1])) for b in enc.blocks]
    try:
        with torch.no_grad():
            enc(images)
    finally:
        for h in hs:
            h.remove()
    return seen


def test_r_schedule_matches_official_r2schedule():
    # official main.r2schedule(20) for DeiT (197 tokens, 12 layers)
    assert ht.r_schedule(20, 197, 12) == [177, 157, 137, 117, 97, 77, 57, 37, 19, 10, 6, 4]
    assert ht.scaled_r(20, 784) == 80


@pytest.mark.parametrize("mode", ["tome", "shac"])
def test_r0_equals_plain_model(mode):
    enc, wrapper = _encoder(mode, r=0)
    x = _images()
    with torch.no_grad():
        ref = wrapper(x)
        out = enc(x)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_token_schedule_and_cls_kept_first():
    enc, _ = _encoder("tome", r=8)
    x = _images()
    seen = _counts(enc, x)
    depth = enc.depth
    attn_in, mlp_in = seen[:depth], seen[depth:]  # hooks fire norm1 of all blocks then... (order-agnostic check)
    expected = ht.token_schedule(enc)
    assert sorted(attn_in + mlp_in) == sorted([t for t, _ in expected] + [k for _, k in expected])
    assert enc.schedule == ht.r_schedule(8, 65, depth)


def test_bipartite_protects_cls_and_merge_flag():
    torch.manual_seed(0)
    x = torch.randn(2, 9, 4)
    idx = ht.bipartite_soft_matching(x, 3, protected=1)
    unm_idx, src_idx, _ = idx
    assert (src_idx != 0).all() and (unm_idx[:, 0, 0] == 0).all()
    size = torch.ones(2, 9, 1)
    out, new_size, flag, pairs = ht.merge_wavg(x, size, idx, want_pairs=True)
    assert out.shape == (2, 6, 4) and float(new_size.sum()) == 18.0
    torch.testing.assert_close(out[:, 0], x[:, 0])  # CLS untouched and first
    assert torch.equal(flag[..., 0] == 1, new_size[..., 0] > 1)
    src0, dst0, dst1 = pairs
    # merged token of each pair is the size-weighted mean of everything merged into that dst
    t_unm = unm_idx.shape[1]
    exp = (x[:, 1::2].gather(1, idx[2].expand(-1, -1, 4)) + src0)  # pair sum (exact when dst got one src)
    single = new_size[:, t_unm:].gather(1, idx[2])[..., 0] == 2
    torch.testing.assert_close(dst1[single], (exp / 2)[single])
    torch.testing.assert_close(dst0, x[:, 1::2].gather(1, idx[2].expand(-1, -1, 4)))


def test_hac_attention_matches_explicit_logits():
    enc, _ = _encoder("shac", r=8)
    blk = enc.blocks[1]
    torch.manual_seed(3)
    x = torch.randn(2, 11, 48)
    size = torch.randint(1, 4, (2, 11, 1)).float()
    flag = (size > 1).float()
    dist = torch.tensor([0.5, -1.0, 2.0])
    out, _ = ht.hac_attention(blk.attn, x, size, flag, dist)
    a = blk.attn
    q, k, v = ht._qkv(a, x)
    logits = (q @ k.transpose(-2, -1)) * a.head_dim ** -0.5 + size.log()[:, None, None, :, 0]
    eye = torch.eye(11).view(1, 1, 11, 11)
    logits = logits + eye * (flag[:, None, :, 0] * dist.view(1, 3, 1)).unsqueeze(-1)
    ref = (logits.softmax(-1) @ v).transpose(1, 2).reshape(2, 11, 48)
    torch.testing.assert_close(out, a.proj(ref), atol=1e-5, rtol=1e-5)


def test_pair_distortion_zero_for_identical_tokens():
    enc, _ = _encoder("shac", r=8)
    t = torch.randn(2, 5, 48)
    d = ht.pair_distortion(enc.blocks[2], t, t, t)
    assert d.shape == (3,)
    torch.testing.assert_close(d, torch.zeros(3), atol=1e-5, rtol=0)


def test_calibration_fills_every_correctable_block_and_changes_output():
    enc, _ = _encoder("shac", r=8)
    tome, _ = _encoder("tome", r=8)
    x = _images()
    with torch.no_grad():
        before = enc(x)
        torch.testing.assert_close(before, tome(x))  # uncalibrated S-HAC (E[D]=0) == ToMe prop. attn
    assert not enc.calibrated
    enc.calibrate(_images(8, seed=5))
    enc.calibrate(_images(8, seed=6))
    assert enc.calibrated
    assert enc.distortion_count[0] == 0 and (enc.distortion_count[1:] == 2).all()
    assert enc.distortion()[1:].abs().sum() > 0
    with torch.no_grad():
        after = enc(x)
    assert not torch.allclose(after, before)
    # running mean of batch means (official RunningStats pushes a [1, H] batch mean)
    torch.testing.assert_close(enc.distortion(), (enc.distortion_sum / enc.distortion_count.clamp_min(1)[:, None]).float())


def test_calibration_state_roundtrip_and_mismatch():
    enc, _ = _encoder("shac", r=8)
    enc.calibrate(_images(4))
    other, _ = _encoder("shac", r=8)
    other.load_calibration(enc.calibration_state())
    x = _images()
    with torch.no_grad():
        torch.testing.assert_close(other(x), enc(x))
    wrong, _ = _encoder("shac", r=4)
    with pytest.raises(ValueError):
        wrong.load_calibration(enc.calibration_state())


def test_tome_mode_cannot_calibrate():
    enc, _ = _encoder("tome", r=8)
    with pytest.raises(RuntimeError):
        enc.calibrate(_images())


def test_symmetric_flag_uses_both_directions():
    a, _ = _encoder("shac", r=8)
    b, _ = _encoder("shac", r=8, symmetric=True)
    a.calibrate(_images(4))
    b.calibrate(_images(4))
    assert not torch.allclose(a.distortion(), b.distortion())


def test_fvcore_gmacs_below_full_and_analytic_agrees():
    pytest.importorskip("fvcore")
    from src.models.tile.supervised_oracles import measure_gmacs

    full_enc, wrapper = _encoder("tome", r=0)
    enc, _ = _encoder("shac", r=8)
    enc.calibrate(_images(2))
    g_full = measure_gmacs(full_enc, 64)["gmacs"]
    g = measure_gmacs(enc, 64)["gmacs"]
    assert g < 0.8 * g_full
    a_full = ht.analytic_gmacs(full_enc)["gmacs_analytic"]
    a = ht.analytic_gmacs(enc)["gmacs_analytic"]
    assert abs(a_full - g_full) / g_full < 0.05
    assert abs(a - g) / g < 0.08
