import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.wsi_pipeline import patch_geometry as pg  # noqa: E402
from tests.helpers.no_gpu import forbid_gpu  # noqa: E402


@pytest.fixture(autouse=True)
def _nogpu(monkeypatch):
    with forbid_gpu(monkeypatch):
        yield


def test_mag_bucket_and_czi_levels():
    assert pg.trident_mag_bucket(0.1112) == 80 and pg.trident_mag_bucket(0.25) == 40 and pg.trident_mag_bucket(0.5) == 20
    assert pg.trident_mag_bucket(0.2273) == 40 and pg.trident_mag_bucket(3.0) is None
    ds = pg.czi_level_downsamples(286720, 180736)
    assert ds[:4] == [1.0, 2.0, 4.0, 8.0] and len(ds) == 10


def test_level_selection_exact_and_resize():
    levels = [1.0, 2.0, 4.0, 8.0]
    assert pg.best_level_and_custom_downsample(levels, 4.0, 0.1) == (2, 1.0)
    lvl, custom = pg.best_level_and_custom_downsample(levels, 4.497, 0.1)
    assert lvl == 2 and custom == pytest.approx(1.1243, abs=1e-3)
    lvl, custom = pg.best_level_and_custom_downsample(levels, 0.5 / 0.7, 0.1)  # upsampling branch
    assert lvl == 0 and custom == pytest.approx(1.4, abs=1e-6)


def test_surgen_window_arithmetic_actual_vs_ideal():
    r = pg.trident_patching(0.11118506602624069, pg.czi_level_downsamples(286720, 180736))
    assert r["mag_bucket"] == 80 and r["patch_size_src_px"] == 2048 and r["step_px"] == 2048
    assert r["patch_size_level0_attr"] == 2048 and r["level_used"] == 2 and r["resize_after_read"] == 1.0
    assert r["fov_um_actual"] == pytest.approx(227.7, abs=0.1) and r["fov_scale_error"] == pytest.approx(-0.1103, abs=1e-3)
    assert r["effective_mpp_um_per_px"] == pytest.approx(0.4447, abs=1e-3)
    assert r["window_px_ideal"] == pytest.approx(2302.5, abs=0.2) and r["downsample_true"] == pytest.approx(4.497, abs=1e-3)
    assert r["ideal_level"] == 2 and r["ideal_resize_factor"] == pytest.approx(1.1243, abs=1e-3)


def test_regular_cohorts_are_self_consistent():
    r40 = pg.trident_patching(0.25, [1.0, 2.0, 4.0, 16.0])
    assert r40["patch_size_src_px"] == 1024 == r40["patch_size_level0_attr"] and r40["level_used"] == 1
    assert abs(r40["fov_scale_error"]) < 1e-9
    r20 = pg.trident_patching(0.5, [1.0, 4.0])
    assert r20["patch_size_src_px"] == 512 == r20["patch_size_level0_attr"] and r20["level_used"] == 0
    r23 = pg.trident_patching(0.2273, [1.0, 2.0, 4.0])  # NDPI: 8.7% smaller FOV, still integral
    assert r23["patch_size_src_px"] == 1024 and r23["fov_scale_error"] == pytest.approx(-0.0908, abs=1e-3)


def test_overlap_changes_step_not_window():
    r = pg.trident_patching(0.25, [1.0, 2.0, 4.0], overlap=64)
    assert r["patch_size_src_px"] == 1024 and r["step_px"] == 1024 - 128
    assert r["patch_size_level0_attr"] == 1024  # attr ignores overlap


def test_drift_and_tile_count():
    d = pg.positional_drift_um(286720, 0.11118506602624069, 2302.5, 2302)
    assert d == pytest.approx(0.5 * 0.111185 * 286720 / 2302, rel=1e-6) and d < 10
    assert pg.grid_tile_count(2048 * 3, 2048 * 2 + 1, 2048) == 9


def test_grid_h1_h2_on_surgen_lattice():
    xy = pg.synthetic_lattice(60, 40, 2048)
    exact = pg.titan_grid_stats(xy, 2048)
    assert exact["collisions"] == 0 and exact["mean_nn_grid"] == pytest.approx(1.0, abs=0.05)
    h1 = pg.titan_grid_stats(xy, 512)  # reference value: every neighbour 4 cells away
    assert h1["collisions"] == 0 and h1["mean_nn_grid"] == pytest.approx(4.0, abs=0.2)
    assert h1["occupancy"] < 0.1 and h1["bbox_cells"] > 10 * exact["bbox_cells"]
    h2 = pg.titan_grid_stats(xy, 2303)  # "real window" > lattice step -> cell merging
    assert h2["collisions"] > 0 and h2["n_cells"] < h2["n_tiles"]


def test_numpy_grid_translation_invariant_and_nonneg():
    xy = pg.synthetic_lattice(10, 10, 1024, origin=(5000, 7000))
    g = pg.numpy_titan_grid(xy, 1024)
    assert g.min() == 0 and g.max(axis=0).tolist() == [9, 9]
    assert (pg.numpy_titan_grid(xy + 12345, 1024) == g).all()


def test_titan_function_agrees_if_available():
    fn = pg.load_titan_preprocess()
    if fn is None:
        pytest.skip("TITAN module cache not present")
    xy = pg.synthetic_lattice(20, 15, 1024)
    s = pg.titan_grid_stats(xy, 512, titan_fn=fn)
    assert s["titan_fn_agrees"] is True
    s2 = pg.titan_grid_stats(pg.synthetic_lattice(20, 15, 1024), 2048, titan_fn=fn)  # collisions
    assert s2["titan_fn_agrees"] is True and s2["collisions"] > 0


def test_estimate_step_exact_gcd_and_noise():
    xy = pg.synthetic_lattice(30, 30, 1024, origin=(333, 17))
    e = pg.estimate_lattice_step(xy)
    assert e["min_diff_x"] == e["gcd_x"] == e["gcd_y"] == 1024 and e["step_estimate"] == 1024.0
    sparse = xy[(xy[:, 0] // 1024 % 2 == 0)]  # odd columns removed -> x gcd 2048, y gcd 1024
    e2 = pg.estimate_lattice_step(sparse)
    assert e2["gcd_x"] == 2048 and e2["gcd_y"] == 1024
    noisy = pg.synthetic_lattice(30, 30, 1024, jitter_px=3.0, seed=2)
    e3 = pg.estimate_lattice_step(noisy, noise_tol=40.0)
    assert e3["step_estimate"] == pytest.approx(1024, abs=8)


def test_estimate_step_degenerate():
    e = pg.estimate_lattice_step(np.array([[0, 0]]))
    assert e["step_estimate"] is None and e["min_diff_x"] is None


def test_classify_and_verdict():
    assert pg.classify_patch_size(512, 2048)["kind"] == "sparse_x4"
    assert pg.classify_patch_size(2048, 2048)["kind"] == "exact"
    assert pg.classify_patch_size(2303, 2048)["kind"] == "collisions"
    assert pg.classify_patch_size(700, 2048)["kind"] == "irregular_gaps"
    v = pg.decide_verdict(trident_attr=2048, empirical_steps=[2048.0, 2048.0], reference_value=512,
                          hypothesis_collisions={"H1": 0, "H2": 120, "H3": 0})
    assert v["patch_size_level0_required"] == 2048 and v["reference_command_correct"] is False
    assert v["hypotheses_with_collisions"] == ["H2"] and v["attr_matches_empirical_step"] is True
    ok = pg.decide_verdict(trident_attr=512, empirical_steps=[512.0], reference_value=512, hypothesis_collisions={})
    assert ok["reference_command_correct"] is True
    bad = pg.decide_verdict(trident_attr=1024, empirical_steps=[2048.0], reference_value=1024, hypothesis_collisions={})
    assert bad["attr_matches_empirical_step"] is False


@pytest.mark.real_read_only
def test_real_surgen_metadata_consistent(real_store_root):
    import pandas as pd

    if real_store_root is None:
        pytest.skip("EAF_WSI_ROOT not set")
    p = Path(real_store_root) / "results/audits/surgen_readiness/surgen_slide_metadata.csv"
    if not p.is_file():
        pytest.skip("no surgen metadata")
    d = pd.read_csv(p).dropna(subset=["mpp_x"])
    assert (d["mpp_x"] < 0.16).all()  # every SURGEN slide falls in TRIDENT's 80x bucket


@pytest.mark.parametrize("step", [512, 1024, 2048])
def test_titan_patch_size_lv0_is_the_slide_lattice_step(step):
    """Synthetic 20x / 40x / SURGEN-80x slides: the shared helper returns the lattice step and TITAN's grid
    indices (numpy copy of its preprocess_features, and TITAN's own function when cached) are contiguous."""
    xy = pg.synthetic_lattice(40, 30, step, tissue_fraction=0.9, origin=(1234, 777))
    psl0 = pg.titan_patch_size_lv0(xy)
    assert psl0 == step
    g = pg.numpy_titan_grid(xy, psl0)
    assert len({tuple(v) for v in g}) == len(xy)  # one tile per grid cell
    for a in (0, 1):
        assert np.array_equal(np.unique(g[:, a]), np.arange(g[:, a].max() + 1))  # contiguous, no holes
    if step > 512:  # the old hard-coded 512 leaves holes (every other index) on 40x / 80x slides
        g512 = pg.numpy_titan_grid(xy, 512)
        assert not np.array_equal(np.unique(g512[:, 0]), np.arange(g512[:, 0].max() + 1))
    fn = pg.load_titan_preprocess()
    if fn is not None:
        import torch

        _, grid, mask = fn(torch.ones(len(xy), 1), torch.from_numpy(xy), psl0)
        assert int(mask.sum()) == len(xy)


def test_titan_patch_size_lv0_40x_and_degenerate():
    xy40 = np.array([[0, 0], [1024, 0], [2048, 1024], [5120, 3072]])
    assert pg.titan_patch_size_lv0(xy40) == 1024
    assert pg.titan_patch_size_lv0(np.array([[100, 200]])) == 512  # single tile -> default
    assert pg.titan_patch_size_lv0(np.array([[0, 0], [0, 2048]])) == 2048  # one axis only
    from src.wsi_pipeline.tile_selection import lattice_step

    assert lattice_step(xy40) == 1024  # the selection grid uses the same helper
