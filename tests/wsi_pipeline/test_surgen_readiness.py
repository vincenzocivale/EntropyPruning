"""Synthetic tests for SURGEN readiness (CPU-only; tmp_path only; never the real store)."""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.wsi_pipeline import surgen_readiness as sr
from src.wsi_pipeline.pathobench_readiness import ReadinessError, validate_task_row, write_manifest
from tests.helpers.no_gpu import forbid_gpu

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "prepare_surgen_readiness.py"
spec = importlib.util.spec_from_file_location("prepare_surgen_readiness", SCRIPT)
script = importlib.util.module_from_spec(spec)
sys.modules["prepare_surgen_readiness"] = script
spec.loader.exec_module(script)  # type: ignore[union-attr]


@pytest.fixture(autouse=True)
def _nogpu(monkeypatch):
    with forbid_gpu(monkeypatch):
        yield


def sid(i: int) -> str:
    return f"SR386_40X_HE_T{i:03d}_01"


def split_rows(task, ids, label="0"):
    rows = []
    for k, i in enumerate(ids):
        r = {"case_id": str(i), "slide_id": sid(i), task: label}  # case_id WITHOUT leading zeros
        for f in range(5):
            r[f"fold_{f}"] = "test" if k % 5 == f else "train"
        if task == "OS":
            r.update({"OS_event": "1", "OS_days": str(100 + i), "OS": "5"})
        rows.append(r)
    return rows


def slides(ids, bad=()):
    return {sid(i): {"readable": i not in bad, "n_files": 1} for i in ids}


def test_truncated_classification_from_error():
    m = {"open_ok": False, "error": "RuntimeError('Not enough data read at offset 5591205792 -> requested')", "file_size_bytes": 3757830144}
    c = sr.classify_slide(m)
    assert not c["readable"] and c["excluded_reason"] == "truncated_download"
    assert sr.classify_slide({"open_ok": False, "error": "boom", "file_size_bytes": 5})["excluded_reason"] == "cannot_open"


def test_coverage_arithmetic_388_minus_4():
    ids = list(range(1, 389))
    bad = {72, 75, 79, 91}
    mp = sr.map_task(split_rows("braf_mutant_binary", ids), slides(ids, bad))
    assert (mp["mapped_cases"], mp["split_cases"]) == (384, 388)
    assert mp["coverage"] == pytest.approx(384 / 388) and mp["coverage"] >= 0.98
    assert mp["unreadable"] == sorted(sid(i) for i in bad)
    os_ids = [i for i in range(1, 145)]
    mp_os = sr.map_task(split_rows("OS", os_ids), slides(os_ids, {91}))
    assert (mp_os["mapped_cases"], mp_os["split_cases"]) == (143, 144)


def test_leading_zero_join_and_no_forced_ambiguity():
    rows = split_rows("OS", [5, 150])  # case_id '5' vs slide T005
    mp = sr.map_task(rows, slides([5, 150]))
    assert mp["mapped_readable"] == sorted([sid(5), sid(150)]) and mp["case_id_leading_zero_stripped_rows"] == 1
    assert sr.padded_case(sid(5)) == "005"
    # case/slide integer disagreement -> ambiguous, not mapped
    bad = split_rows("OS", [5]); bad[0]["case_id"] = "6"
    mp = sr.map_task(bad, slides([5]))
    assert mp["ambiguous"] == [sid(5)] and mp["mapped_cases"] == 0
    # a raw stem present twice is ambiguous; a missing one is reported as missing
    mp = sr.map_task(split_rows("OS", [5, 6]), {sid(5): {"readable": True, "n_files": 2}})
    assert mp["ambiguous"] == [sid(5)] and mp["missing_raw"] == [sid(6)]


def _mp(cov_ids=range(1, 101), bad=()):
    ids = list(cov_ids)
    rows = split_rows("OS", ids)
    return rows, sr.map_task(rows, slides(ids, set(bad))), sr.fold_summary(rows), sr.task_counts("OS", "survival", rows)


def test_task_row_validates_and_os_label():
    rows, mp, fs, ct = _mp(bad={1})
    r = sr.task_row("OS", mp, ct, fs, "manifests/x/surgen_OS_manifest.csv", "cmd", 1.0, "ok", 100)
    v = validate_task_row(r)
    assert v["readiness"] == "ready_for_gpu_extraction" and v["blocker"] == ""
    assert "survival_uncensored_selected_on_event" in v["notes"] and "secondary/exploratory" in v["notes"]
    assert not v["manifest_path"].startswith("/")


def test_low_coverage_is_blocked_and_valid():
    rows, mp, fs, ct = _mp(bad={1, 2, 3, 4, 5})  # 95/100
    r = sr.task_row("OS", mp, ct, fs, "m.csv", "cmd", 1.0, "ok", 100)
    assert r["readiness"] == "blocked_data" and r["blocker"] and r["next_command"] == ""
    validate_task_row(r)
    with pytest.raises(ReadinessError):
        validate_task_row({**r, "readiness": "ready_for_gpu_extraction"})


def test_manifest_relative_paths_and_determinism(tmp_path):
    root = tmp_path / "root"
    v = []
    for i in (3, 1, 2):
        v.append({"slide_id": sid(i), "raw_path": f"datasets/x/{sid(i)}.czi", "readable": i != 2, "width": 1000, "height": 2000,
                  "mpp_x": 0.1112, "mpp_y": 0.1112, "n_levels": 3, "pixel_type": "Bgr24", "size_bytes": 10})
    rows = sr.build_manifest_rows(v, {sid(1): ["OS", "braf_mutant_binary"]})
    assert [r["slide_id"] for r in rows] == [sid(3), sid(1)] and rows[1]["in_tasks"] == "OS;braf_mutant_binary"
    assert all(not r["raw_path"].startswith("/") for r in rows)
    a = write_manifest(tmp_path / "a" / "m.csv", rows, sr.MANIFEST_COLUMNS)
    b = write_manifest(tmp_path / "b" / "m.csv", list(reversed(rows)), sr.MANIFEST_COLUMNS)
    assert a == b
    assert sr.rel_to_root(root / "datasets" / "a.czi", root) == "datasets/a.czi"
    plan = sr.build_plan_rows(v, 3000.0)
    assert len(plan) == 2 and plan[0]["is_estimate"] == "true" and plan[0]["pyramid_level_used"] == 2
    assert plan[0]["resize_factor"] == pytest.approx(1.1243, abs=1e-3) and "ESTIMATE" in plan[0]["notes"]


def test_excluded_and_missing_rows():
    verif = [{"slide_id": sid(72), "raw_path": "r/x.czi", "readable": False, "excluded_reason": "truncated_download",
              "error": "e", "size_bytes": 10}]
    ex = sr.build_excluded_rows(verif, {sid(72): ["OS", "braf_mutant_binary"]})
    assert ex[0]["excluded_reason"] == "truncated_download" and ex[0]["tasks_affected"] == "OS;braf_mutant_binary"
    m = sr.missing_rows(ex)[0]
    assert m["item_type"] == "slide" and m["reason"] == "truncated_download" and "curl" in m["action"] and "-C -" in m["action"]


def test_gpu_commands_contain_required_steps():
    text = "\n".join(sr.gpu_commands(400))
    for needle in ("pip install pylibCZIrw", "--mag 20", "--patch-size 512", "--encoder conch_v15", "src02_keep15",
                   "cache_wsi_teacher.py", "export_wsi_eaf_embeddings.py --dataset-key surgen_v1 --variant eaf_final --cohorts ''"):
        assert needle in text


def test_runtime_check_shape():
    info = sr.runtime_check()
    assert "pylibCZIrw_importable" in info and "pip install" in info["install_command"]


def test_end_to_end_synthetic_no_writes_outside(tmp_path, monkeypatch, capsys):
    """Fake store: real script run() with a fake CZI backend; only tmp_path is touched."""
    from src.wsi_pipeline import czi_reader as cr
    from tests.wsi_pipeline.test_czi_reader import FakeBackend, make_czi_file, metadata_dict  # noqa: F401

    root = tmp_path / "store"
    raw = root / sr.SUBSETS["raw_dir"]
    raw.mkdir(parents=True)
    ids = list(range(1, 11))
    for i in ids:
        (raw / f"{sid(i)}.czi").write_bytes(b"x" * 8)
    for task, (_, ttype) in sr.TASKS.items():
        d = root / sr.SUBSETS["splits"] / task
        d.mkdir(parents=True)
        rows = split_rows(task, ids)
        with open(d / "k=all.tsv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
            w.writeheader(); w.writerows(rows)

    def fake_meta(path, backend=None):
        i = int(Path(path).stem.split("_T")[1][:3])
        if i == 3:
            raise RuntimeError("Not enough data read at offset 999999 -> requested: 160 bytes")
        return {"path": path, "file_size_bytes": 8, "warnings": [], "width": 20000, "height": 10000, "mpp": 0.1112, "mpp_x": 0.1112,
                "mpp_y": 0.1112, "mpp_isotropic": True, "is_rgb_like": True, "is_multi_scene": False, "pixel_types": ["Bgr24"],
                "n_levels": 4, "level_downsamples": [1.0, 2.0, 4.0, 8.0], "n_scenes": 1}

    monkeypatch.setattr(cr, "backend_available", lambda: True)
    monkeypatch.setattr(cr, "read_czi_metadata", fake_meta)
    before = {p for p in tmp_path.rglob("*")}
    args = script.argparse.Namespace(root=str(root), out_dir=None, manifest_dir=None, czi_site_packages=[], workers=1, tissue_fraction=0.4)
    res = script.run(args)
    assert res["raw_data_unchanged"] and res["gpu_used"] is False and res["cpu_only"] is True
    assert res["os_status"] == "survival_uncensored_selected_on_event" and res["n_tasks"] == 5
    assert res["excluded"] == [sid(3)] and res["n_readable"] == 9
    out = root / script.AUDIT_REL
    trows = list(csv.DictReader(open(out / "pathobench_task_readiness.csv")))
    assert len(trows) == 5
    for r in trows:
        assert not r["manifest_path"].startswith("/") and r["coverage"] == "0.9"
        assert r["readiness"] == "blocked_data"  # 9/10 < 0.98 -> blocked, by contract
    idx = list(csv.DictReader(open(out / "pathobench_manifest_index.csv")))
    assert any(r["manifest_path"].endswith("surgen_manifest.csv") for r in idx)
    new = {p for p in tmp_path.rglob("*")} - before
    assert all(str(p).startswith(str(root)) for p in new)
    man = list((root / script.MANIFEST_REL).glob("*.csv"))
    assert all("/" not in c.split(",")[0] for c in [open(m).readline() for m in man])
    # a second run refuses to overwrite
    with pytest.raises(SystemExit):
        script.run(args)


def test_multi_scene_slide_readable_unless_needed():
    m = {"open_ok": True, "mpp": 0.11, "is_rgb_like": True, "is_multi_scene": True, "warnings": []}
    c = sr.classify_slide(m)
    assert c["readable"] and c["blockers"] == ["multi_scene"]
    v = [sr.verification_row(sid(1), "a.czi", m), sr.verification_row(sid(2), "b.czi", m)]
    sr.apply_blockers_to_needed(v, {sid(1): c["blockers"], sid(2): c["blockers"]}, {sid(1)})
    assert not v[0]["readable"] and v[0]["excluded_reason"].startswith("unusable:") and v[1]["readable"]
