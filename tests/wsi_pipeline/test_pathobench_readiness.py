import pytest

from src.wsi_pipeline import pathobench_readiness as pr


def _row(**kw):
    base = dict(dataset="d", task="t", raw_available="yes", raw_format="svs", mapped_cases=10, split_cases=10, coverage=1.0,
                mpp_status="ok", manifest_path="m.csv", cache_full_status="absent", cache_eaf_status="absent", blocker="",
                readiness="ready_for_gpu_extraction", next_command="python x.py", disk_estimate_gb=1, notes="")
    base.update(kw)
    return base


def test_states_are_exactly_four():
    assert set(pr.STATES) == {"ready", "ready_for_gpu_extraction", "blocked_data", "excluded_by_protocol"}


def test_valid_rows_pass_and_invalid_state_rejected():
    assert pr.validate_task_row(_row())["readiness"] == "ready_for_gpu_extraction"
    with pytest.raises(pr.ReadinessError):
        pr.validate_task_row(_row(readiness="maybe"))


def test_ready_requires_complete_caches_and_no_blocker():
    with pytest.raises(pr.ReadinessError):
        pr.validate_task_row(_row(readiness="ready"))
    pr.validate_task_row(_row(readiness="ready", cache_full_status="complete", cache_eaf_status="complete", next_command=""))
    with pytest.raises(pr.ReadinessError):
        pr.validate_task_row(_row(readiness="ready", cache_full_status="complete", cache_eaf_status="complete", blocker="x"))


def test_gpu_ready_needs_coverage_manifest_command_and_no_blocker():
    for bad in (dict(coverage=0.9), dict(manifest_path=""), dict(next_command=""), dict(blocker="truncated")):
        with pytest.raises(pr.ReadinessError):
            pr.validate_task_row(_row(**bad))
    with pytest.raises(pr.ReadinessError):  # complete caches must be 'ready'
        pr.validate_task_row(_row(cache_full_status="complete", cache_eaf_status="complete"))


def test_blocked_and_excluded_need_reason():
    for st in ("blocked_data", "excluded_by_protocol"):
        with pytest.raises(pr.ReadinessError):
            pr.validate_task_row(_row(readiness=st))
        pr.validate_task_row(_row(readiness=st, blocker="reason", coverage=0.1))


def test_manifest_is_deterministic_and_frozen(tmp_path):
    rows = [{"slide_id": "b", "x": 2}, {"slide_id": "a", "x": 1}]
    h1 = pr.write_manifest(tmp_path / "m.csv", rows, ("slide_id", "x"))
    assert (tmp_path / "m.csv").read_text().splitlines()[1].startswith("a,")
    assert pr.write_manifest(tmp_path / "m.csv", list(reversed(rows)), ("slide_id", "x")) == h1   # idempotent
    with pytest.raises(pr.ReadinessError):
        pr.write_manifest(tmp_path / "m.csv", rows + [{"slide_id": "c", "x": 3}], ("slide_id", "x"))


def test_merge_and_duplicate_detection(tmp_path):
    d1, d2 = tmp_path / "a", tmp_path / "b"
    ds = dict(dataset="d1", raw_available="yes", raw_format="svs", n_raw_slides=1, n_raw_slides_readable=1, n_split_slides=1,
              mapped_slides=1, coverage=1.0, mpp_status="ok", manifest_path="m", manifest_sha256="h", cache_full_status="absent",
              cache_eaf_status="absent", blocker="", readiness="ready_for_gpu_extraction", next_command="c", disk_estimate_gb=1, notes="")
    pr.write_readiness_outputs(d1, [ds], [_row(dataset="d1")])
    pr.write_readiness_outputs(d2, [dict(ds, dataset="d2")], [_row(dataset="d2")])
    out = pr.merge_readiness([d1, d2], tmp_path / "u")
    assert len(pr.read_rows(out["pathobench_task_readiness.csv"])) == 2
    d3 = tmp_path / "c"
    pr.write_readiness_outputs(d3, [ds], [_row(dataset="d1")])
    with pytest.raises(pr.ReadinessError):
        pr.merge_readiness([d1, d3], tmp_path / "u2")
