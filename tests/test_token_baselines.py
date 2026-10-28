"""EAF ablations cls_topk / rand_tok (src/models/wsi/token_baselines.py) on a tiny TITAN built from TITAN's own cached
vision_transformer.py (random weights, CPU). Skipped when the TITAN remote code is not in the HF modules cache."""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.models.wsi import token_baselines as tb

HF_MODULES = Path(os.environ.get("HF_MODULES_CACHE", Path.home() / ".cache/huggingface/modules"))
REVS = sorted((HF_MODULES / "transformers_modules/MahmoodLab/TITAN").glob("*/vision_transformer.py"))
pytestmark = pytest.mark.skipif(not REVS, reason="TITAN remote code not cached")


class TinyTitan(nn.Module):
    def __init__(self):
        super().__init__()
        sys.path.insert(0, str(HF_MODULES))
        vt = importlib.import_module(f"transformers_modules.MahmoodLab.TITAN.{REVS[-1].parent.name}.vision_transformer")
        torch.manual_seed(0)
        self.vision_encoder = vt.VisionTransformer(embed_dim=96, depth=4, num_heads=12, mlp_patch_embed_dim=32,
                                                   attentional_pool="parallel", attn_pooler_queries=4,
                                                   attn_pooler_heads=2).eval()

    def encode_slide_from_patch_features(self, f, c, psl0):
        return self.vision_encoder(f, c, psl0, no_proj=True)


@pytest.fixture(scope="module")
def slide():
    g = torch.Generator().manual_seed(1)
    cells = torch.randperm(400, generator=g)[:120]  # irregular tissue on a 20x20 grid, shuffled input order
    coords = torch.stack([cells // 20, cells % 20], 1) * 512 + 1000
    return torch.randn(120, 32, generator=g), coords


@pytest.fixture(scope="module")
def titan():
    return TinyTitan()


@pytest.mark.parametrize("method", tb.METHODS)
def test_keep_all_equals_vanilla(titan, slide, method):
    feats, coords = slide
    ref = titan.encode_slide_from_patch_features(feats, coords, 512).reshape(-1)
    out = tb.TokenBaselineTitan(titan, method, layer=1, keep_ratio=1.0)(feats, coords)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("method", tb.METHODS)
def test_kept_count_matches_ratio(titan, slide, method):
    feats, coords = slide
    m = tb.TokenBaselineTitan(titan, method, layer=1, keep_ratio=0.15, seed=3)
    out = m(feats, coords)
    assert out.shape == (96,) and torch.isfinite(out).all()
    assert m.last_tokens_kept == round(0.15 * 120)
    ref = titan.encode_slide_from_patch_features(feats, coords, 512).reshape(-1)
    assert not torch.allclose(out, ref)


def test_rand_tok_seeded(titan, slide):
    feats, coords = slide
    run = lambda s: tb.TokenBaselineTitan(titan, "rand_tok", layer=1, keep_ratio=0.15, seed=s)(feats, coords)  # noqa: E731
    assert torch.equal(run(0), run(0)) and not torch.equal(run(0), run(1))


def test_timing_arm_ids():
    from src.wsi_pipeline.efficiency import parse_arm

    a = parse_arm("bl__rand_tok__r0.15_s2__tile__titan")
    assert (a.method, a.budget, a.seed) == ("rand_tok", 0.15, 2)
    assert parse_arm("bl__cls_topk__r0.15__none__titan@opt").profile == "opt"
    for bad in ("bl__cls_topk__r0.15__tile_wsi__titan", "bl__cls_topk__r0.15__tile__meanpool",
                "bl__rand_tok__k10__tile__titan"):
        with pytest.raises(ValueError):
            parse_arm(bad)


def test_run_arm_once_times_the_scorer_inside_the_slide_encoder(titan, slide):
    import numpy as np

    from src.wsi_pipeline.efficiency import ArmModels, parse_arm, run_arm_once

    feats, coords = slide
    arm = parse_arm("bl__cls_topk__r0.15__tile__titan")
    enc = tb.TokenBaselineTitan(titan, arm.method, layer=1, keep_ratio=arm.budget)
    m = ArmModels(tile_encoder=lambda x: x, slide_encoder=enc, wsi_keep_ratio=arm.budget, batch_size=64)
    r = run_arm_once(arm, m, coords=coords.numpy(), slide_row={"slide_id": "s"},
                     batches_for=lambda idx: (feats[torch.as_tensor(idx[i:i + 64])] for i in range(0, len(idx), 64)),
                     device=torch.device("cpu"), amp_dtype=None)
    assert (r["n_tiles_encoded"], r["wsi_tokens_after"]) == (120, enc.last_tokens_kept) and r["wsi_latency_seconds"] > 0
    assert np.isclose(r["wsi_tokens_after"] / r["wsi_tokens_before"], 0.15, atol=0.01)
