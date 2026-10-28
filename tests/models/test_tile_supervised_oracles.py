"""CPU tests for the SUPERVISED token-reduction oracles (src/models/tile/supervised_oracles.py).

A tiny random timm ViT wrapped with a CONCH-v1.5-style attentional pooler stands in for the tile FM.
"""
from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")
pytest.importorskip("peft")
pytest.importorskip("einops")

import torch.nn as nn  # noqa: E402

from src.models import ThunderBackboneAdapter  # noqa: E402
from src.models.tile import supervised_oracles as so  # noqa: E402


class AttentionalPooler(nn.Module):
    """Same attributes / math as CONCH v1.5's pooler (one query set, multi-head cross-attention)."""

    def __init__(self, dim=48, out=32, queries=1, heads=2):
        super().__init__()
        from einops import rearrange, repeat  # noqa: F401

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
            img_size=64, patch_size=8, embed_dim=48, depth=8, num_heads=3, num_classes=0)
        self.attn_pool_contrast = AttentionalPooler()

    def forward(self, x):
        tokens = self.trunk.forward_features(x)
        return self.attn_pool_contrast(tokens)[:, 0]


def _encoder(method, **kw):
    torch.manual_seed(0)
    wrapper = Wrapper().eval()
    adapter = ThunderBackboneAdapter(wrapper)
    if method == "cropr":
        kw.setdefault("pruning_rate", 4)  # tiny model: 64 patches
    spec = so.OracleSpec(method=method, **kw)
    enc = so.SupervisedOracleEncoder(wrapper, adapter, spec, n_classes=3, embed_out_dim=32, lora_r=2)
    return enc.eval(), wrapper


def _images(n=3):
    torch.manual_seed(1)
    return torch.randn(n, 3, 64, 64)


def _token_counts(enc, images):
    counts = []
    handles = [b.register_forward_pre_hook(lambda _m, i: counts.append(i[0].shape[1])) for b in enc.blocks]
    # blocks are called via attn_residual/mlp_residual for some methods: hook norm1 instead
    for h in handles:
        h.remove()
    handles = [b.norm1.register_forward_pre_hook(lambda _m, i: counts.append(i[0].shape[1])) for b in enc.blocks]
    try:
        with torch.no_grad():
            enc(images)
    finally:
        for h in handles:
            h.remove()
    return [c - enc.prefix for c in counts]


def test_scale_locations():
    assert so.scale_locations(24) == (6, 12, 18)
    assert so.scale_locations(12) == (3, 6, 9)
    assert so.scale_locations(8) == (2, 4, 6)


def test_softmax_with_policy_all_ones_is_softmax():
    logits = torch.randn(2, 3, 5, 5)
    out = so.softmax_with_policy(logits, torch.ones(2, 5), eps=0.0)
    torch.testing.assert_close(out, logits.softmax(-1))


def test_softmax_with_policy_masks_keys_but_keeps_self():
    logits = torch.randn(1, 1, 4, 4)
    policy = torch.tensor([[1.0, 1.0, 0.0, 1.0]])
    out = so.softmax_with_policy(logits, policy, eps=0.0)
    assert torch.all(out[0, 0, [0, 1, 3], 2] == 0)
    assert out[0, 0, 2, 2] > 0
    torch.testing.assert_close(out.sum(-1), torch.ones(1, 1, 4))


@pytest.mark.parametrize("method,kw", [("evit_ft", {"keep_rate": 1.0}), ("dynamicvit", {"keep_rate": 1.0})])
def test_keep_all_equals_plain_model(method, kw):
    enc, wrapper = _encoder(method, **kw)
    images = _images()
    with torch.no_grad():
        ref = wrapper(images)
        with enc.adapters_disabled():
            out = enc(images)["embedding"]
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_diffrate_keep_all_equals_plain_model():
    enc, wrapper = _encoder("diffrate", granularity=8)
    with torch.no_grad():
        for m in list(enc.prune_proxies) + list(enc.merge_proxies):
            m.logits.zero_()
            m.logits[0] = 50.0  # candidate 0 = keep every token
    images = _images()
    with torch.no_grad():
        torch.testing.assert_close(enc(images)["embedding"], wrapper(images), atol=1e-5, rtol=1e-5)


def test_teacher_is_lora_free_full_model():
    enc, wrapper = _encoder("dynamicvit")
    with torch.no_grad():
        for n, p in enc.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.5)
        teacher = enc.teacher(_images())["embedding"]
        assert not torch.allclose(wrapper(_images()), teacher, atol=1e-4)  # adapters are live in the wrapper
        with enc.adapters_disabled():
            torch.testing.assert_close(teacher, wrapper(_images()), atol=1e-5, rtol=1e-5)


def test_dynamicvit_eval_token_schedule():
    enc, _ = _encoder("dynamicvit", keep_rate=0.7)
    n = enc.n_patches
    assert enc.locations == (2, 4, 6)
    counts = _token_counts(enc, _images())
    expected = so.realised_tokens(enc)
    assert counts == expected
    assert expected[2] == int(n * 0.7) and expected[4] == int(n * 0.49) and expected[6] == int(n * 0.7 ** 3)


def test_evit_eval_token_schedule_and_fusion():
    enc, _ = _encoder("evit_ft", keep_rate=0.7)
    counts = _token_counts(enc, _images())
    assert counts == so.realised_tokens(enc)
    n = enc.n_patches
    assert counts[3] == math.ceil(0.7 * n) + 1  # kept + one fused token after block 2


def test_evit_keep_rate_schedule():
    assert so.evit_keep_rate(0, 300, 0.7) == 1.0
    assert so.evit_keep_rate(299, 300, 0.7) == pytest.approx(0.7)
    mid = so.evit_keep_rate(60, 300, 0.7)
    assert 0.7 < mid < 1.0


def test_diffrate_proxy_mask_and_gradient():
    proxy = so.DiffRateProxy(patch_number=64, granularity=8, prefix=1)
    with torch.no_grad():
        proxy.logits.copy_(torch.linspace(-1, 1, len(proxy.candidates)))
    kept = proxy.kept()
    mask = proxy.token_mask()
    assert set(mask.detach().unique().tolist()) <= {0.0, 1.0}
    assert int(mask.detach().sum()) == kept
    mask.sum().backward()
    assert proxy.logits.grad is not None and proxy.logits.grad.abs().sum() > 0


def test_diffrate_training_mask_matches_eval_pruning():
    """Pruning only (no merge): the masked training forward equals the real pruned inference (DiffRate's claim)."""
    enc, _ = _encoder("diffrate", granularity=8)
    with torch.no_grad():
        for i, (pm, mm) in enumerate(zip(enc.prune_proxies, enc.merge_proxies)):
            pm.logits.zero_()
            mm.logits.zero_()
            mm.logits[0] = 50.0
            pm.logits[0] = 50.0
            if i == 3:
                pm.logits[0] = 0.0
                pm.logits[4] = 50.0  # keep 64 - 32 = 32 patches from block 3 on
    images = _images()
    enc.eval()
    with torch.no_grad():
        ref = enc(images)["embedding"]
    enc.train()
    with torch.no_grad():
        out = enc(images)
    torch.testing.assert_close(out["embedding"], ref, atol=2e-4, rtol=2e-4)
    assert so.realised_tokens(enc.eval())[4] == 32


@pytest.mark.parametrize("method", ["dynamicvit", "evit_ft", "diffrate"])  # cropr/dyt: test_dyt_and_cropr_training_steps
def test_one_training_step(method):
    enc, _ = _encoder(method, keep_rate=0.7, granularity=8, target_flops_ratio=0.5)
    enc.train()
    images, y = _images(4), torch.tensor([0, 1, 2, 1])
    out = enc(images)
    if method == "dynamicvit":
        t = enc.teacher(images)
        loss, _ = so.dynamicvit_loss(out["logits"], y, t["logits"], out["tokens"], t["tokens"], out["mask"],
                                     out["decisions"], enc.keep_ratios)
        assert len(out["decisions"]) == 3 and out["tokens"].shape[1] == enc.n_patches
    elif method == "evit_ft":
        loss = nn.functional.cross_entropy(out["logits"], y)
    else:
        loss, parts = so.diffrate_loss(out["logits"], y, out["gmacs"], enc.target_gmacs)
        assert out["gmacs"].requires_grad
    assert torch.isfinite(loss)
    loss.backward()
    trainable = {n for n, p in enc.named_parameters() if p.requires_grad}
    with_grad = {n for n, p in enc.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
    assert with_grad and with_grad <= trainable
    if method == "diffrate":
        assert all("proxies" in n for n in trainable)
    else:
        assert any("lora_" in n for n in with_grad) and any(n.startswith("head") for n in with_grad)
        assert not any("proxies" in n for n in trainable)
    if method == "dynamicvit":
        assert any(n.startswith("predictors") for n in with_grad)


def test_trainable_state_roundtrip():
    enc, _ = _encoder("evit_ft")
    state = {k: torch.randn_like(v) for k, v in enc.trainable_state_dict().items()}
    enc.load_trainable_state_dict(state)
    for k, v in enc.trainable_state_dict().items():
        torch.testing.assert_close(v, state[k])


@pytest.mark.parametrize("method,kw", [("dynamicvit", {"keep_rate": 0.7}), ("evit_ft", {"keep_rate": 0.7}),
                                       ("diffrate", {"granularity": 8})])
def test_fvcore_gmacs_below_full(method, kw):
    pytest.importorskip("fvcore")
    enc, wrapper = _encoder(method, **kw)
    reduced = so.measure_gmacs(enc, 64)["gmacs"]
    full = so.measure_gmacs(wrapper, 64)["gmacs"]
    assert 0 < reduced < full


def test_diffrate_analytic_full_matches_formula():
    enc, _ = _encoder("diffrate")
    n, c, depth = enc.n_patches + 1, enc.embed_dim, enc.depth
    expected = (n * c * 8 * 8 * 3 + depth * (4 * n * c * c + 2 * n * n * c + 8 * n * c * c)) / 1e9
    assert enc.analytic_full_gmacs() == pytest.approx(expected)


@pytest.mark.parametrize("method,kw", [("dynamicvit", {"keep_rate": 0.7}), ("evit_ft", {"keep_rate": 0.7}),
                                       ("diffrate", {"granularity": 8})])
def test_observed_schedule_and_analytic_gmacs(method, kw):
    enc, _ = _encoder(method, **kw)
    sched = so.observed_tokens(enc, _images(1))
    assert [a - enc.prefix for a, _ in sched] == so.realised_tokens(enc)
    assert all(b <= a for a, b in sched)
    full = [(enc.n_patches + 1, enc.n_patches + 1)] * enc.depth
    assert so.analytic_gmacs(enc, sched)["gmacs_analytic"] < so.analytic_gmacs(enc, full)["gmacs_analytic"]
    if method == "evit_ft":
        assert sched[2][1] == math.ceil(0.7 * enc.n_patches) + 2  # MLP of the drop block runs on kept + fused + CLS


def test_diffrate_loss_unit_scale():
    logits, y = torch.zeros(2, 3), torch.tensor([0, 1])
    _, a = so.diffrate_loss(logits, y, torch.tensor(10.0), 8.0)
    _, b = so.diffrate_loss(logits, y, torch.tensor(10.0), 8.0, unit_scale=0.5)
    assert float(a["flops"]) == pytest.approx(4.0) and float(b["flops"]) == pytest.approx(1.0)


def test_cropr_schedule_llf_and_scorer():
    enc, _ = _encoder("cropr", pruning_rate=4)
    sched = so.observed_tokens(enc, _images(1))
    n = enc.n_patches
    # modules after blocks 0..depth-3 prune 5, 4, 4, ...; last block sees every token again (LLF)
    assert [a - 1 for a, _ in sched] == so.realised_tokens(enc)
    assert sched[1][0] == n + 1 - 5 and sched[2][0] == n + 1 - 9
    assert sched[-1][0] == n + 1
    mod = enc.cropr[0]
    x = torch.randn(2, 7, enc.embed_dim)
    _, train_scores = mod(x)
    torch.testing.assert_close(mod.score(x), train_scores)  # inference scorer = training attention logits


def test_cropr_no_llf():
    enc, _ = _encoder("cropr", pruning_rate=4, llf=False)
    sched = so.observed_tokens(enc, _images(1))
    assert len(enc.cropr) == enc.depth - 1 and sched[-1][0] < enc.n_patches + 1


def test_dyt_complete_model_equals_frozen_when_adapters_zero():
    enc, wrapper = _encoder("dyt")
    images = _images()
    enc.complete_model = True
    with torch.no_grad():
        torch.testing.assert_close(enc(images)["embedding"], wrapper(images), atol=1e-5, rtol=1e-5)
    enc.complete_model = False
    with torch.no_grad():  # dispatching everything (huge bias) = complete model
        for d in enc.dispatchers:
            d.bias.fill_(50.0)
        torch.testing.assert_close(enc(images)["embedding"], wrapper(images), atol=1e-5, rtol=1e-5)
        for d in enc.dispatchers:
            d.bias.fill_(-50.0)  # dispatch nothing: MLPs skipped for patch tokens
        sched = so.observed_tokens(enc, _images(1))
    assert all(b == 1 for _, b in sched)  # only CLS runs the MLP


def test_dyt_and_cropr_training_steps():
    for method in ("dyt", "cropr"):
        enc, _ = _encoder(method, pruning_rate=4)
        enc.train()
        images, y = _images(4), torch.tensor([0, 1, 2, 1])
        out = enc(images)
        if method == "dyt":
            enc.complete_model = True
            comp = enc(images)["logits"]
            enc.complete_model = False
            loss, parts = so.dyt_loss(out["logits"], comp, y, out["token_select"])
            assert len(out["token_select"]) == enc.depth
        else:
            loss, _ = so.cropr_loss(out["logits"], out["aux_logits"], y)
            assert len(out["aux_logits"]) == len(enc.cropr)
        loss.backward()
        trainable = {n for n, p in enc.named_parameters() if p.requires_grad}
        grads = {n for n, p in enc.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
        assert grads <= trainable
        if method == "dyt":
            assert not any("lora_" in n for n in trainable)
            assert any(n.startswith("dispatchers") for n in grads) and any(n.startswith("adapters") for n in grads)
        else:
            assert any("lora_" in n for n in grads) and any(n.startswith("cropr") for n in grads)
            # stop-gradient: auxiliary losses alone never reach the backbone
            enc.zero_grad()
            out = enc(images)
            sum(nn.functional.cross_entropy(a, y) for a in out["aux_logits"]).backward()
            assert all(p.grad is None or p.grad.abs().sum() == 0 for n, p in enc.named_parameters() if "lora_" in n)


@pytest.mark.parametrize("method", ["cropr", "dyt"])
def test_fvcore_new_methods(method):
    pytest.importorskip("fvcore")
    enc, wrapper = _encoder(method, pruning_rate=4)
    assert so.measure_gmacs(enc, 64)["gmacs"] > 0
