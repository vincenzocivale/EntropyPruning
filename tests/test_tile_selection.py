"""CPU checks for src/wsi_pipeline/tile_selection.py (synthetic inputs only).

Exact agreement with the official TTIS (QuIIL/TTIS@ceb08d3, clustering + fps_centroid sampling, cuML shimmed by
sklearn) code was verified out of tree; cluster_k is compared to the official Yottixel get_mosaic
(KimiaLabMayo/yottixel@7ef1239) when $EAF_YOTTIXEL_REPO points to a clone. Neither repo has a redistributable
license, so they are not vendored here; see docs/wsi_baselines.md.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.wsi_pipeline import tile_selection as ts


def _slide(n_side=30, step=1024, seed=0, keep=0.7):
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(n_side), np.arange(n_side))
    xy = np.stack([gx.ravel(), gy.ravel()], 1)
    xy = xy[rng.random(len(xy)) < keep] * step + np.array([4096, 2048])
    return xy.astype(np.int32), rng.normal(size=(len(xy), 16)).astype(np.float32)


@pytest.mark.parametrize("method", ["random_k", "grid", "cluster_k", "ttis", "topk_scores"])
def test_deterministic_sorted_unique_in_range(method):
    xy, f = _slide()
    s = np.random.default_rng(1).random(len(xy))
    kw = dict(features=f, scores=s, budget=0.1, seed=3, patch_size_level0=1024)
    a, b = ts.select_tiles(method, xy, **kw), ts.select_tiles(method, xy, **kw)
    assert np.array_equal(a, b) and len(a) > 0
    assert np.all(np.diff(a) > 0) and a.min() >= 0 and a.max() < len(xy)


def test_budget_respected():
    xy, f = _slide()
    n = len(xy)
    assert ts.budget_to_k(0.1, n) == int(n * 0.1) and ts.budget_to_k(25, n) == 25 and ts.budget_to_k(10**6, n) == n
    assert ts.budget_to_k(1.0, n) == n and ts.budget_to_k(1e-9, n) == 1
    for bad in (0, -1, 0.0, 1.5):
        with pytest.raises(ValueError):
            ts.budget_to_k(bad, n)
    assert len(ts.select_tiles("random_k", xy, budget=0.1)) == int(n * 0.1)
    assert len(ts.select_tiles("random_k", xy, budget=25)) == 25
    assert len(ts.select_tiles("topk_scores", xy, scores=np.arange(n), budget=7)) == 7
    assert not np.array_equal(ts.select_tiles("random_k", xy, budget=50, seed=0), ts.select_tiles("random_k", xy, budget=50, seed=1))
    # cluster_k / ttis keep >= 1 tile per (sub-)cluster, so the ratio is a per-cluster floor
    assert len(ts.select_tiles("cluster_k", xy, features=f, budget=0.2, seed=724)) >= int(n * 0.2) * 0.8
    assert len(ts.select_tiles("ttis", xy, features=f, budget=1.0)) == n


def test_topk_scores_picks_highest():
    s = np.array([0.1, 0.9, 0.5, 0.9, 0.2])
    assert ts.topk_scores(s, 2).tolist() == [1, 3]
    xy = np.zeros((5, 2)) + np.arange(5)[:, None] * 512
    assert ts.select_tiles("topk_scores", xy, scores=s, budget=3).tolist() == [1, 2, 3]


@pytest.mark.parametrize("step", [512, 1024, 2048])
@pytest.mark.parametrize("stride", [2, 3, 4])
def test_grid_keeps_regular_lattice(step, stride):
    xy, _ = _slide(step=step)
    assert ts.lattice_step(xy) == step
    idx = ts.select_tiles("grid", xy, budget=1.0, stride=stride, patch_size_level0=step)
    g = (xy[idx] - xy.min(0)) // step
    assert len({tuple(v) for v in g % stride}) == 1  # one phase -> spacing is a multiple of the stride
    assert abs(len(idx) / len(xy) - 1 / stride**2) < 0.05
    assert ts.grid_stride_for_ratio(0.25) == 2 and ts.grid_stride_for_ratio(0.11) == 3 and ts.grid_stride_for_ratio(1.0) == 1


def test_ttis_structure_and_fps():
    xy, f = _slide()
    clusters = ts.ttis_clusters(xy, f, n_clusters=256, seed=2025)
    allidx = np.concatenate(clusters)
    assert len(allidx) == len(xy) and len(np.unique(allidx)) == len(xy) and len(clusters) <= 256
    # FPS: first point is the centroid-nearest one, then each next point is the farthest from those chosen
    pts = np.array([[0, 0], [1, 0], [10, 0], [5, 0], [0, 1]], dtype=np.float32)
    assert ts.fps(pts, 3, 0).tolist() == [0, 2, 3]
    with pytest.raises(ValueError):
        ts.select_tiles("ttis", xy, budget=0.1)


def test_cluster_k_needs_rgb_features_and_spreads_spatially():
    xy, _ = _slide(n_side=40)
    with pytest.raises(ValueError):
        ts.select_tiles("cluster_k", xy, budget=0.05)
    rgb = np.random.default_rng(0).random((len(xy), 3))
    sel = xy[ts.select_tiles("cluster_k", xy, features=rgb, budget=0.05, seed=724)]
    mid = xy.min(0) + (xy.max(0) - xy.min(0)) / 2
    assert len({(bool(a), bool(b)) for a, b in (sel > mid)}) == 4  # the mosaic covers all four quadrants


def _official_get_mosaic():
    """yottixel_kimianet/helper_functions.py::get_mosaic, extracted verbatim (ast) from a local clone of
    KimiaLabMayo/yottixel@7ef1239 ($EAF_YOTTIXEL_REPO). The research-only EULA forbids vendoring it here."""
    import ast
    import os
    from pathlib import Path

    from sklearn.cluster import KMeans

    path = Path(os.environ.get("EAF_YOTTIXEL_REPO", "/nonexistent")) / "yottixel_kimianet/helper_functions.py"
    if not path.is_file():
        pytest.skip("set EAF_YOTTIXEL_REPO to a clone of KimiaLabMayo/yottixel@7ef1239")
    fn = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "get_mosaic")
    ns = {"np": np, "KMeans": KMeans}
    exec(compile(ast.Module([fn], []), str(path), "exec"), ns)
    return ns["get_mosaic"]


@pytest.mark.parametrize("trial", range(3))
@pytest.mark.parametrize("pct", [2, 5, 20, 40])
def test_cluster_k_equals_official_get_mosaic(trial, pct):
    get_mosaic = _official_get_mosaic()
    rng = np.random.default_rng(trial)
    xy, _ = _slide(n_side=int(rng.integers(20, 40)), step=512, seed=trial)
    rgb = rng.random((len(xy), 3))  # Yottixel feature: mean RGB / 255 at 5x
    # official patch dicts: wsi_loc = [h, w] (row, col) at level 0, tissue already filtered (TRIDENT)
    patches = np.array([{"tissue_coverage": 1.0, "rgb_histogram": rgb[i], "wsi_loc": [int(xy[i, 1]), int(xy[i, 0])],
                         "i": i} for i in range(len(xy))], dtype=object)
    official = sorted(p["i"] for p in get_mosaic(patches, 9, 0.7, pct))
    ours = ts.select_tiles("cluster_k", xy, features=rgb, budget=pct / 100, seed=724).tolist()
    assert ours == official


def test_map_lowres_to_highres():
    hi = np.array([[x, y] for x in range(0, 4096, 512) for y in range(0, 4096, 512)])  # 8x8 tiles of 512
    # one 2 MPP-like footprint of 896 px at (512, 512): centres at 768, 1280 inside [512, 1408) -> 2x2
    sel = ts.map_lowres_to_highres(np.array([[512, 512]]), 896, hi, 512)
    assert {tuple(hi[i]) for i in sel} == {(512, 512), (512, 1024), (1024, 512), (1024, 1024)}
    anyov = ts.map_lowres_to_highres(np.array([[512, 512]]), 896, hi, 512, mode="any")
    assert len(anyov) == 4  # 512..1408 overlaps tiles at 512, 1024 only (1536 starts after 1408)
    shifted = ts.map_lowres_to_highres(np.array([[700, 700]]), 896, hi, 512, mode="any")
    assert len(shifted) == 9
    full = ts.map_lowres_to_highres(np.array([[0, 0]]), 4096, hi, 512)
    assert len(full) == 64 and len(ts.map_lowres_to_highres(np.empty((0, 2)), 896, hi, 512)) == 0
