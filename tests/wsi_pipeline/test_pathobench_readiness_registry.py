import csv
import json
from pathlib import Path

import pytest

from src.wsi_pipeline import pathobench_readiness as pr
from src.wsi_pipeline import pathobench_readiness_registry as reg
from tests.helpers.no_gpu import forbid_gpu


def _task(ds, task, state="ready_for_gpu_extraction", **kw):
    row = dict(dataset=ds, task=task, raw_available="yes", raw_format="svs", mapped_cases=10, split_cases=10, coverage=1.0,
               mpp_status="ok", manifest_path="m.csv", cache_full_status="absent", cache_eaf_status="absent", blocker="",
               readiness=state, next_command="python x.py", disk_estimate_gb=1, notes="")
    if state in ("blocked_data", "excluded_by_protocol"):
        row["blocker"] = "reason"
    row.update(kw)
    return row


def _dsrow(ds, state="ready_for_gpu_extraction"):
    return dict(dataset=ds, raw_available="yes", raw_format="svs", n_raw_slides=1, n_raw_slides_readable=1, n_split_slides=1,
                mapped_slides=1, coverage=1.0, mpp_status="ok", manifest_path="m", manifest_sha256="h", cache_full_status="absent",
                cache_eaf_status="absent", blocker="" if state == "ready_for_gpu_extraction" else "b", readiness=state,
                next_command="c", disk_estimate_gb=1, notes="")


def _write_ds(base, name, ds, tasks, manifest_rows=()):
    pr.write_readiness_outputs(base / name, [_dsrow(ds, tasks[0]["readiness"])], tasks, [], manifest_rows)


def test_normalize_text_rewrites_store_and_trident_paths():
    root = "/some/where/WSI"
    s = reg.normalize_text(f"export EAF_WSI_ROOT={root} && run --trident-repo /home/u/repos/TRIDENT --wsi-dir {root}/x", root)
    assert root not in s and "$EAF_WSI_ROOT/x" in s and "$TRIDENT_REPO" in s and "/home/u" not in s
    assert reg.normalize_text(None, root) == ""


def test_manifest_verification_detects_sha_and_rows(tmp_path):
    p = tmp_path / "manifests" / "d" / "m.csv"
    sha = pr.write_manifest(p, [{"slide_id": "a"}, {"slide_id": "b"}], ("slide_id",))
    ok = dict(dataset="d", manifest_path="manifests/d/m.csv", n_rows=2, sha256=sha)
    assert reg.verify_manifest_index([ok], tmp_path) == []
    assert any("sha256" in x for x in reg.verify_manifest_index([dict(ok, sha256="0" * 64)], tmp_path))
    assert any("n_rows" in x for x in reg.verify_manifest_index([dict(ok, n_rows=5)], tmp_path))
    assert any("missing" in x for x in reg.verify_manifest_index([dict(ok, manifest_path="nope.csv")], tmp_path))


def test_build_unified_merges_validates_and_ignores_unlisted_dirs(tmp_path):
    base = tmp_path / "results" / "audits" / "pathobench_readiness"
    _write_ds(base, "a", "dsA", [_task("dsA", "t1"), _task("dsA", "t2", "blocked_data", coverage=0.1)])
    _write_ds(base, "b", "dsB", [_task("dsB", "t1", "excluded_by_protocol")])
    _write_ds(base, "a_superseded_run1", "dsA", [_task("dsA", "t1")])  # never listed -> never read
    with forbid_gpu(pytest.MonkeyPatch()):
        res = reg.build_unified(base, tmp_path / "out", tmp_path, names=("a", "b"), overrides=())
    assert res["counts"] == {"ready_for_gpu_extraction": 1, "blocked_data": 1, "excluded_by_protocol": 1}
    assert [r["dataset"] for r in res["dataset_rows"]] == ["dsA", "dsB"]
    assert res["problems"] == []


def test_duplicate_task_rows_and_bad_state_rejected(tmp_path):
    base = tmp_path / "base"
    _write_ds(base, "a", "dsA", [_task("dsA", "t1")])
    _write_ds(base, "b", "dsA", [_task("dsA", "t1")])
    with pytest.raises(reg.RegistryError, match="duplicate"):
        reg.build_unified(base, tmp_path / "o", tmp_path, names=("a", "b"), overrides=())
    with pytest.raises(pr.ReadinessError):
        pr.validate_task_row(_task("x", "y", "maybe"))


def test_missing_per_dataset_dir_is_an_error(tmp_path):
    with pytest.raises(reg.RegistryError):
        reg.build_unified(tmp_path, tmp_path / "o", tmp_path, names=("nope",))


def test_snapshot_is_deterministic_and_readme_lists_everything(tmp_path):
    base = tmp_path / "base"
    _write_ds(base, "a", "dsA", [_task("dsA", "t2"), _task("dsA", "t1", "blocked_data", coverage=0.2)])
    res = reg.build_unified(base, tmp_path / "out", tmp_path, names=("a",), overrides=())
    h1 = reg.write_snapshot(tmp_path / "snap.csv", res["task_rows"])
    assert reg.write_snapshot(tmp_path / "snap.csv", list(reversed(res["task_rows"]))) == h1
    md = reg.render_readme(res["dataset_rows"], res["task_rows"])
    for needle in ("dsA", "t1", "t2", "blocked_data", "ready_for_gpu_extraction"):
        assert needle in md
    assert all(f"`{s}`" in md for s in pr.STATES)


def test_script_end_to_end_without_repo_outputs(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("bpr", Path(__file__).resolve().parents[2] / "scripts/evaluation/build_pathobench_readiness.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    base = tmp_path / "results" / "audits" / "pathobench_readiness"
    _write_ds(base, "a", "dsA", [_task("dsA", "t1")])
    rc = mod.main(["--root", str(tmp_path), "--dirs", "a", "--overrides", "--out-dir", str(tmp_path / "u"), "--no-repo-outputs"])
    assert rc == 0
    rc_json = json.loads((tmp_path / "u" / "RUN_COMPLETE.json").read_text())
    assert rc_json["cpu_only"] is True and rc_json["gpu_used"] is False and rc_json["manifests_verified"] is True
    assert rc_json["task_state_counts"] == {"ready_for_gpu_extraction": 1}


def test_override_dir_replaces_rows_and_records_supersession(tmp_path):
    base = tmp_path / "base"
    _write_ds(base, "a", "dsA", [_task("dsA", "t1", "blocked_data", coverage=0.0), _task("dsA", "t2")])
    _write_ds(base, "ov", "dsA", [_task("dsA", "t1", "blocked_data", coverage=1.0, blocker="decoder only")])
    res = reg.build_unified(base, tmp_path / "out", tmp_path, names=("a",), overrides=("ov",))
    t1 = next(r for r in res["task_rows"] if r["task"] == "t1")
    assert str(t1["coverage"]) == "1.0" and len(res["task_rows"]) == 2
    assert res["superseded"] == [{"dataset": "dsA", "task": "t1", "was": "blocked_data"}]


def test_catalog_blocks_are_generated_from_registry_and_unknown_dataset_raises():
    rows = [_task("dsA", "t2"), _task("dsA", "t1", "blocked_data", coverage=0.1)]
    text = "x\n<!-- readiness:begin dataset=dsA -->\nOLD\n<!-- readiness:end -->\ny\n"
    out = reg.sync_catalog_text(text, rows)
    assert "OLD" not in out and "t1=`blocked_data`, t2=`ready_for_gpu_extraction`" in out and "`mixed`" in out
    assert reg.sync_catalog_text(out, rows) == out  # idempotent
    with pytest.raises(reg.RegistryError):
        reg.sync_catalog_text("<!-- readiness:begin dataset=nope -->\nz\n<!-- readiness:end -->", rows)
