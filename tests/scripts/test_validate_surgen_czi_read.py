import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.evaluation import validate_surgen_czi_read as v  # noqa: E402


def test_tissue_cells_and_quantile_picks_deterministic():
    thumb = np.full((100, 200, 3), 255, np.uint8)
    thumb[:, :100] = 120  # left half tissue
    cells = v.tissue_cells(thumb, width=200 * 2048 // 10, height=100 * 2048 // 10)
    assert cells and all(c < 10 for c, _ in cells)  # only left half
    assert v.tissue_cells(thumb, 200 * 2048 // 10, 100 * 2048 // 10) == cells
    picks = v.pick_quantiles(cells)
    assert len(picks) == 3 and picks[0] == cells[round(0.2 * (len(cells) - 1))] and v.pick_quantiles([]) == []


def test_compare_images_identical_and_noisy():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    same = v.compare_images(a, a)
    assert same["mae"] == 0 and same["max_abs"] == 0 and same["ssim"] == pytest.approx(1.0)
    noisy = np.clip(a.astype(int) + rng.integers(-5, 6, a.shape), 0, 255).astype(np.uint8)
    assert 0 < v.compare_images(a, noisy)["mae"] < 5


def test_bicubic_shape():
    assert v.bicubic(np.zeros((512, 512, 3), np.uint8)).shape == (448, 448, 3)
