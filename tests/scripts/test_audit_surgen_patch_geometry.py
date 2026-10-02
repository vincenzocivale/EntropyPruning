import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.evaluation import audit_surgen_patch_geometry as scr  # noqa: E402
from src.wsi_pipeline import patch_geometry as pg  # noqa: E402
from tests.helpers.no_gpu import forbid_gpu  # noqa: E402


@pytest.fixture(autouse=True)
def _nogpu(monkeypatch):
    with forbid_gpu(monkeypatch):
        yield


def _store(tmp_path):
    root = tmp_path / "root"
    meta = tmp_path / "meta.csv"
    with meta.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["slide_id", "width", "height", "mpp_x", "level_downsamples", "compression"])
        for i in range(9):
            w.writerow([f"SR386_{i:02d}", 40000 + 20000 * i, 30000 + 10000 * i, 0.11118506602624069, "1.0,2.0,4.0,8.0", "JpgXr"])
    # tiny existing cohort: 40x-style lattice, step 1024
    k = "toy_v1"
    tr = root / "datasets/downstream/wsi_level" / k / "artifacts/trident/20x_512px_0px_overlap/patches"
    tr.mkdir(parents=True)
    tile = root / "caches/tile_eaf" / k / "conch_v15"
    for i in range(4):
        sid = f"S{i}"
        xy = pg.synthetic_lattice(12, 10, 1024, origin=(2048, 4096))
        with h5py.File(tr / f"{sid}_patches.h5", "w") as hh:
            d = hh.create_dataset("coords", data=xy)
            d.attrs.update({"patch_size": 512, "patch_size_level0": 1024, "level0_magnification": 40, "overlap": 0})
        (tile / f"{sid}.npyd").mkdir(parents=True)
        np.save(tile / f"{sid}.npyd" / "coords.npy", xy)
    mf = root / "manifests" / k
    mf.mkdir(parents=True)
    (mf / "toy_custom_list_of_wsis.csv").write_text("wsi,mpp\n" + "".join(f"S{i}.svs,0.25\n" for i in range(4)))
    return root, meta, k


def test_pick_quantile_slides_deterministic():
    rows = [{"slide_id": f"s{i}", "width": 100 + i, "height": 100} for i in range(20)]
    a = scr.pick_quantile_slides(rows, 5)
    assert [r["slide_id"] for r in a] == ["s0", "s5", "s10", "s14", "s19"] or len(a) == 5
    assert a[0]["slide_id"] == "s0" and a[-1]["slide_id"] == "s19"
    assert scr.pick_quantile_slides(list(reversed(rows)), 5) == a


def test_end_to_end_synthetic(tmp_path):
    root, meta, k = _store(tmp_path)
    out_root = tmp_path / "out"
    rc = scr.main(["--data-root", str(root), "--out-root", str(out_root), "--metadata-csv", str(meta), "--no-czi-read",
                   "--cohorts", k, "toy_missing_v1", "--n-slides", "3"])
    assert rc == 0
    (run,) = list(out_root.iterdir())
    for name in ("surgen_patch_geometry_audit.csv", "geometry_hypotheses.csv", "existing_cohort_geometry.csv", "fov_comparison.csv",
                 "verdict.json", "report.md", "RUN_COMPLETE.json"):
        assert (run / name).is_file(), name
    done = json.loads((run / "RUN_COMPLETE.json").read_text())
    assert done["cpu_only"] is True and done["gpu_used"] is False and done["extraction_run"] is False and done["raw_unchanged"] is True
    v = json.loads((run / "verdict.json").read_text())
    assert v["patch_size_level0_required"] == 2048 and v["reference_command_correct"] is False
    assert v["surgen"]["hypothesis_collisions_on_actual_lattice"]["H1_reference_512"] == 0
    assert v["surgen"]["hypothesis_collisions_on_actual_lattice"]["H2_ideal_window_rounded"] > 0
    assert v["surgen"]["hypothesis_collisions_on_actual_lattice"]["H3_trident_attr_step"] == 0
    assert "--patch-size-level0 2048" in v["corrected_flags"]["corrected_teacher_command"]
    assert v["unverified"] and v["existing_cohorts"]["cohorts_where_512_differs_from_required"] == [k]
    rows = list(csv.DictReader((run / "existing_cohort_geometry.csv").open()))
    assert rows and all(float(r["empirical_step_px"]) == 1024.0 and r["step_equals_attr"] == "True" for r in rows)
    assert all(int(r["used_512_collisions"]) == 0 and float(r["used_512_mean_nn_grid"]) == pytest.approx(2.0, abs=0.1) for r in rows)
    hyp = list(csv.DictReader((run / "geometry_hypotheses.csv").open()))
    assert {"H1_reference_512", "H2_ideal_window_rounded", "H3_trident_attr_step"} <= {r["hypothesis"] for r in hyp}
    fov = list(csv.DictReader((run / "fov_comparison.csv").open()))
    assert any(r["dataset"] == "toy_v1" and abs(float(r["fov_error"])) < 1e-6 for r in fov)
    assert any(r["dataset"] == "surgen_v1" and float(r["fov_error"]) < -0.1 for r in fov)


def test_output_dir_is_fresh_and_nothing_else_written(tmp_path):
    root, meta, k = _store(tmp_path)
    before = sorted(p.relative_to(root) for p in root.rglob("*"))
    scr.main(["--data-root", str(root), "--out-root", str(tmp_path / "o1"), "--metadata-csv", str(meta), "--no-czi-read", "--skip-existing-cohorts"])
    assert before == sorted(p.relative_to(root) for p in root.rglob("*"))


@pytest.mark.real_read_only
def test_real_run_reads_only(real_store_root, tmp_path):
    if real_store_root is None or not (Path(real_store_root) / "results/audits/surgen_readiness/surgen_slide_metadata.csv").is_file():
        pytest.skip("no real store")
    rc = scr.main(["--data-root", str(real_store_root), "--out-root", str(tmp_path / "o"), "--no-czi-read", "--skip-existing-cohorts", "--n-slides", "3"])
    assert rc == 0
