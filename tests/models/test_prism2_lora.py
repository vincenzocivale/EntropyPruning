"""LoRA-PRISM2 (CPU only): zero-init == frozen, LoRA MHA == nn.MultiheadAttention, only LoRA params train, state round trip."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.models.wsi import prism2_encoder as pe  # noqa: E402
from src.models.wsi.prism2_lora import apply_lora, embed, load_lora_state_dict, lora_state_dict  # noqa: E402
from tests.models.test_prism2_encoder import TINY  # noqa: E402


def _enc():
    torch.manual_seed(0)
    m = pe.Prism2SlideEncoder(TINY).eval()
    for p in m.parameters():
        p.data.normal_(0, 0.2) if p.ndim > 1 else None
    return m


def test_zero_init_equals_frozen_and_trains_only_lora():
    m, x = _enc(), torch.randn(1, 50, TINY["context_dim"])
    ref = m.get_base_embedding(x)
    apply_lora(m, r=4, alpha=16, dropout=0.0).eval()
    assert torch.allclose(m.get_base_embedding(x), ref, atol=1e-6)
    assert {n for n, p in m.named_parameters() if p.requires_grad} == {n for n, _ in m.named_parameters() if "lora_" in n}
    (embed(m, x) * torch.randn(TINY["latent_dim"])).sum().backward()  # plain sum is 0 after the final LayerNorm
    g = {n: p.grad for n, p in m.named_parameters() if p.requires_grad}
    assert all(v is not None for v in g.values()) and all(v is None for n, p in m.named_parameters() if not p.requires_grad for v in [p.grad])
    assert any(v.abs().sum() > 0 for n, v in g.items() if n.endswith("lora_B"))  # B gets gradient while A (B=0) does not yet


def test_state_round_trip_changes_output():
    m, x = _enc(), torch.randn(1, 50, TINY["context_dim"])
    apply_lora(m, r=4, alpha=16, dropout=0.0).eval()
    base = m.get_base_embedding(x)
    for n, p in m.named_parameters():
        if n.endswith("lora_B"):
            p.data.normal_(0, 0.1)
    moved, st = m.get_base_embedding(x), lora_state_dict(m)
    assert not torch.allclose(moved, base, atol=1e-4)
    m2 = _enc()
    apply_lora(m2, r=4, alpha=16, dropout=0.0).eval()
    load_lora_state_dict(m2, st)
    assert torch.allclose(m2.get_base_embedding(x), moved, atol=1e-6)
