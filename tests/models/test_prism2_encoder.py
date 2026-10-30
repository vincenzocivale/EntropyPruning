"""PRISM2 slide encoder: SDPA stand-in for flash_attn_varlen_func, masking, batching, official-module parity (CPU only)."""

from __future__ import annotations

import importlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

from src.models.wsi import prism2_encoder as pe  # noqa: E402

TINY = dict(latent_dim=64, latent_seq=8, context_dim=32, mhsa_heads=4, perceiver_depth=1, transformer_depth=2,
            xattn_heads=4, xattn_kv_heads=2, mlp_mult=2, pooler="xattn", pooler_tokens=["contrastive"])


def varlen_reference(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None, causal=False):
    """Pure-torch semantics of flash_attn_varlen_func (non-causal, GQA: q head h -> kv head h // (H/Hkv)), per-slide loop."""
    assert not causal
    H, Hkv = q.shape[1], k.shape[1]
    out = torch.empty_like(q)
    for i in range(len(cu_seqlens_q) - 1):
        qs, ks = slice(int(cu_seqlens_q[i]), int(cu_seqlens_q[i + 1])), slice(int(cu_seqlens_k[i]), int(cu_seqlens_k[i + 1]))
        for h in range(H):
            kh = h // (H // Hkv)
            p = torch.softmax((q[qs, h] @ k[ks, kh].T) * q.shape[-1] ** -0.5, dim=-1)
            out[qs, h] = p @ v[ks, kh]
    return out


def _lens_mask(lens, lk):
    return torch.arange(lk)[None] < torch.tensor(lens)[:, None]


def _model(seed=0):
    torch.manual_seed(seed)
    m = pe.Prism2SlideEncoder(TINY).eval()
    for p in m.parameters():  # random latents/queries are already N(0,1); make every weight non-trivial
        p.data.normal_(0, 0.2) if p.ndim > 1 else None
    return m


def test_sdpa_equals_varlen_reference():
    torch.manual_seed(0)
    lens, Lq, H, Hkv, d = [5, 17, 1, 9], 6, 4, 2, 8
    mask = _lens_mask(lens, max(lens))
    q, k, v = torch.randn(4, Lq, H, d), torch.randn(4, max(lens), Hkv, d), torch.randn(4, max(lens), Hkv, d)
    got = pe.cross_attention_sdpa(q, k, v, mask)
    cu_k = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()])
    ref = varlen_reference(q.reshape(-1, H, d), k[mask], v[mask], torch.arange(0, 4 * Lq + 1, Lq), cu_k)
    torch.testing.assert_close(got.reshape(-1, H, d), ref, atol=1e-5, rtol=1e-5)


def test_padding_and_permutation_invariance():
    m, n = _model(), 23
    x = torch.randn(1, n, 32)
    base = m.get_base_embedding(x)
    padded = torch.cat([x, 100 * torch.randn(1, 40, 32)], 1)  # garbage padding must not leak
    mask = _lens_mask([n], n + 40)
    torch.testing.assert_close(m.get_base_embedding(padded, mask), base, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(m.get_base_embedding(x[:, torch.randperm(n)]), base, atol=1e-5, rtol=1e-5)


def test_batch_of_one_equals_batch_of_many():
    m, lens = _model(1), [11, 30, 4]
    slides = [torch.randn(1, n, 32) for n in lens]
    batch = torch.zeros(3, max(lens), 32)
    for i, s in enumerate(slides):
        batch[i, : lens[i]] = s[0]
    many = m.get_base_embedding(batch, _lens_mask(lens, max(lens)))
    for i, s in enumerate(slides):
        torch.testing.assert_close(many[i], m.get_base_embedding(s)[0], atol=1e-5, rtol=1e-5)


# ---- parity with Paige's official modeling_prism2.py (flash_attn replaced by the pure-torch varlen reference) ----


@pytest.fixture(scope="module")
def official():
    try:
        snap = pe.find_snapshot()
    except FileNotFoundError:
        pytest.skip("PRISM2 snapshot not in the HF cache")
    pytest.importorskip("transformers.modeling_utils")  # import before the stub: transformers probes flash_attn
    stub = types.ModuleType("flash_attn")
    stub.flash_attn_varlen_func = varlen_reference
    sys.modules["flash_attn"] = stub
    sys.path.insert(0, str(snap))
    try:
        sys.modules.pop("modeling_prism2", None)
        mod = importlib.import_module("modeling_prism2")
        cfgmod = importlib.import_module("configuration_prism2")
    except Exception as exc:  # transformers too old for the remote code
        pytest.skip(f"official remote code not importable here: {exc!r}")
    finally:
        sys.path.remove(str(snap))
        sys.modules.pop("flash_attn", None)
    return mod, cfgmod, snap


def _official_resampler(official, cfg):
    mod, cfgmod, _ = official
    return mod.PerceiverResampler(cfgmod.Prism2Config(**cfg)).eval()


def test_matches_official_module_random_weights(official):
    mod = official[0]
    mine = _model(2)
    off = _official_resampler(official, {**TINY, "mlp_activation": "gelu", "share_xattn_start_layer": 99, "share_tf_start_layer": 99})
    off.load_state_dict(mine.state_dict(), strict=True)  # identical parameter names and shapes
    lens = [13, 29]
    x = torch.randn(2, max(lens), 32)
    mask = _lens_mask(lens, max(lens))
    ref = off(x, mask.int())["contrastive"][:, 0]
    torch.testing.assert_close(mine.get_base_embedding(x, mask), ref, atol=1e-5, rtol=1e-4)


def test_real_weights_cpu_forward_and_official_parity(official):
    cfg = pe.json.loads((official[2] / "config.json").read_text())
    enc = pe.load_prism2_slide_encoder(official[2])
    torch.manual_seed(0)
    x = torch.randn(1, 500, 1280)
    out = enc.get_base_embedding(x)
    assert out.shape == (1, 2560) and torch.isfinite(out).all() and out.std() > 0
    off = _official_resampler(official, cfg)
    off.load_state_dict(enc.state_dict(), strict=True)
    ref = off(x, torch.ones(1, 500, dtype=torch.int32))["contrastive"][:, 0]
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
    assert torch.nn.functional.cosine_similarity(out, ref).item() > 0.99999
