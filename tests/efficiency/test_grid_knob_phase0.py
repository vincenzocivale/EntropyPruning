"""Grid arm knob ``g<stride>`` in wsi_efficiency_v1 timing (Phase 0, task 0.2; CPU only, no model weights).

Regression for timing_compute_rerun_20261017T020731: ``bl__grid__g2__*`` reached
``tile_selection.select_tiles`` with ``budget=None`` and ``stride=None`` -> TypeError in ``budget_ratio``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline import efficiency as eff  # noqa: E402

GRID_ARMS = [f"bl__grid__g{s}__{e}__titan" for s in (2, 3, 4) for e in ("none", "tile_wsi")]


def _lattice(n_side: int, step: int = 512) -> np.ndarray:
    yy, xx = np.mgrid[:n_side, :n_side]
    return np.stack([xx.ravel() * step, yy.ravel() * step], 1).astype(np.int64)


def test_grid_stride_parsing():
    assert [eff.grid_stride(k) for k in ("g2", "g3", "g4", "g1")] == [2, 3, 4, 1]
    for k in ("", "g", "g0", "gx", "k25", "r0.10", "s2"):
        assert eff.grid_stride(k) is None


@pytest.mark.parametrize("arm_id", GRID_ARMS)
def test_grid_arms_construct(arm_id):
    a = eff.parse_arm(arm_id)
    assert a.method == "grid" and a.arm_id == arm_id and eff.grid_stride(a.knob) == int(a.knob[1:])


def test_bad_grid_knob_fails_at_construction():
    with pytest.raises(ValueError, match="grid takes g<stride>"):
        eff.parse_arm("bl__grid__x2__none__titan")


@pytest.mark.parametrize("stride", [2, 3, 4])
def test_model_bank_grid_selector_passes_stride(monkeypatch, stride):
    bank = eff.ModelBank(eaf_wsi_root=Path("/nonexistent"), device="cpu", compile_tile_encoder=False)
    monkeypatch.setattr(bank, "slide_encoder", lambda *a, **k: (lambda f, xy: f.mean(0), None))
    monkeypatch.setattr(bank, "tile_encoder", lambda *a, **k: (lambda x: x, 4, 4, {"compile": False}))
    m = bank.arm_models(eff.parse_arm(f"bl__grid__g{stride}__none__titan"))
    xy = _lattice(24)
    idx = np.asarray(m.selector(xy, features=None))
    g = (xy[idx] - xy.min(0)) // 512
    assert len({tuple(v) for v in g % stride}) == 1
    assert len(idx) == pytest.approx(len(xy) / stride**2, rel=0.05)
