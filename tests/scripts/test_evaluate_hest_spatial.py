"""Synthetic end-to-end tests for scripts/evaluation/evaluate_hest_spatial.py (tmp_path only)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "evaluation"))

import evaluate_hest_spatial as ev  # noqa: E402
from src.wsi_pipeline import hest_spatial_protocol as hp  # noqa: E402
from src.wsi_pipeline.tcga_run_registry import classify_run  # noqa: E402

_spec = importlib.util.spec_from_file_location("hsp_builder", REPO / "tests" / "wsi_pipeline" / "test_hest_spatial_protocol.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
make_dataset = _mod.make_dataset


def run(cfg_path, out_root, *extra):
    return ev.main(["--config", str(cfg_path), "--out-root", str(out_root), "--n-bootstrap", "40", *extra])


def only_run_dir(out_root):
    dirs = [d for d in Path(out_root).iterdir() if d.is_dir()]
    assert len(dirs) == 1
    return dirs[0]


def test_dry_run_prints_plan_and_writes_nothing(tmp_path, capsys):
    cfg = make_dataset(tmp_path)
    out_root = tmp_path / "out"
    assert ev.main(["--config", str(cfg), "--out-root", str(out_root), "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert "DRY RUN" in text and "informativeness NOT computed" in text and "wsi_spot_resolved" in text
    assert "cohort breast (primary)" in text and "cohort kidney (secondary_separate)" in text
    assert "train       patients=  8" in text and "ELIGIBLE" in text and "memory plan" in text
    assert "Pearson" not in text
    assert not out_root.exists()


def test_full_run_outputs_and_markers(tmp_path):
    cfg = make_dataset(tmp_path)
    out_root = tmp_path / "out"
    assert run(cfg, out_root) == 0
    d = only_run_dir(out_root)
    assert d.name.endswith("__full_vs_eaf_keep15")
    for name in ["spatial_audit.csv", "task_results.csv", "paired_deltas.csv", "program_summary.csv",
                 "exclusions_or_weak_signal.csv", "split_audit.csv", "predictions.csv", "qualitative_examples.csv",
                 "run_provenance.json", "RUN_COMPLETE.json", "validation_sanity.csv", "level_status.csv"]:
        assert (d / name).exists(), name
    assert not (d / "RUN_ABORTED.json").exists()
    marker = json.loads((d / "RUN_COMPLETE.json").read_text())
    assert marker["status"] == "complete" and marker["level"] == "tile" and marker["primary_cohort"] == "breast"
    assert marker["audit_ok"] is marker["patient_pairing_ok"] is marker["leakage_audit_ok"] is True
    assert marker["metrics_validated"] is True and marker["representation"] == "eaf_keep15"
    assert marker["n_cohort_program_analyses"] == 2 * 2 * 2                          # cohorts x programs x analyses
    assert classify_run(d).valid
    newest = max(p.stat().st_mtime_ns for p in d.iterdir() if p.name != "RUN_COMPLETE.json")
    assert (d / "RUN_COMPLETE.json").stat().st_mtime_ns >= newest                     # written LAST
    paired = pd.read_csv(d / "paired_deltas.csv")
    assert set(paired.cohort) == {"breast", "kidney"} and set(paired.analysis) == set(hp.ANALYSES)
    assert set(paired.level) == {"tile"}
    kid = paired[paired.cohort == "kidney"]
    assert (kid[kid.analysis == hp.CV_ANALYSIS].n_patients == 10).all()
    assert (paired[(paired.cohort == "breast") & (paired.analysis == hp.PRIMARY_ANALYSIS)].n_patients == 2).all()
    ex = pd.read_csv(d / "exclusions_or_weak_signal.csv")
    wsi = ex[ex.level == "wsi_spot_resolved"]
    assert len(wsi) == 1 and wsi.status.iloc[0] == "not_defined" and "one pooled embedding" in wsi.reason.iloc[0].lower()
    lv = pd.read_csv(d / "level_status.csv")
    assert lv.set_index("level").status.to_dict() == {"tile": "defined", "wsi_spot_resolved": "not_defined"}
    audit = pd.read_csv(d / "split_audit.csv")
    assert (audit.patient_overlap == 0).all() and audit[hp.SPLIT_AUDIT_FLAGS].all().all()
    assert set(audit.analysis) == set(hp.ANALYSES) and (audit.analysis == hp.CV_ANALYSIS).sum() == 10
    sa = pd.read_csv(d / "spatial_audit.csv")
    assert {"n_patients", "n_slides", "n_spots", "coordinates_available", "n_missing_full_embeddings"} <= set(sa)
    preds = pd.read_csv(d / "predictions.csv")
    assert {"cohort", "analysis", "fold", "slide_id", "spot_id", "patient_id", "program", "representation",
            "y_true", "y_pred"} <= set(preds)
    assert not preds.groupby(["cohort", "analysis", "program", "representation"]).spot_id.apply(lambda s: s.duplicated().any()).any()
    prov = json.loads((d / "run_provenance.json").read_text())
    assert prov["config_sha256"] and prov["metrics_self_check"]["passed"] and prov["libraries"]["sklearn"]
    assert {"spots", "expression", "split", "gmt", "full_embeddings", "eaf_embeddings"} <= set(prov["files"])
    from make_hest_main_table import check_run  # the table builder must accept the run
    assert check_run(d)[0]


def test_cohort_and_program_options(tmp_path):
    cfg = make_dataset(tmp_path)
    out_root = tmp_path / "out"
    run(cfg, out_root, "--cohorts", "breast", "--analyses", hp.PRIMARY_ANALYSIS, "--programs", "stromal_ecm")
    d = only_run_dir(out_root)
    paired = pd.read_csv(d / "paired_deltas.csv")
    assert set(paired.cohort) == {"breast"} and set(paired.program) == {"stromal_ecm"} and set(paired.analysis) == {hp.PRIMARY_ANALYSIS}
    assert json.loads((d / "RUN_COMPLETE.json").read_text())["n_cohort_program_analyses"] == 1


def test_failure_writes_aborted_and_no_complete(tmp_path):
    cfg = make_dataset(tmp_path, break_eaf_ids=True)                # Full/EAF spot pairing broken
    out_root = tmp_path / "out"
    with pytest.raises(hp.PairingError):
        run(cfg, out_root)
    d = only_run_dir(out_root)
    assert not (d / "RUN_COMPLETE.json").exists()
    aborted = json.loads((d / "RUN_ABORTED.json").read_text())
    assert aborted["status"] == "aborted" and "PairingError" in aborted["reason"]
    assert not classify_run(d).valid


def test_failure_in_metrics_self_check_flag(tmp_path, monkeypatch):
    cfg = make_dataset(tmp_path)
    monkeypatch.setattr(hp, "metrics_self_check", lambda: dict(passed=False, checks=[], tolerance=0))
    run(cfg, tmp_path / "out", "--cohorts", "breast", "--analyses", hp.PRIMARY_ANALYSIS)
    marker = json.loads((only_run_dir(tmp_path / "out") / "RUN_COMPLETE.json").read_text())
    assert marker["metrics_validated"] is False


def test_unknown_cohort_and_existing_dir_refused(tmp_path, monkeypatch):
    cfg = make_dataset(tmp_path)
    with pytest.raises(hp.ProtocolError):
        run(cfg, tmp_path / "out", "--cohorts", "liver")
    monkeypatch.setattr(hp, "run_dir_name", lambda c, stamp=None: "fixed__full_vs_eaf_keep15")
    run(cfg, tmp_path / "out", "--cohorts", "breast", "--analyses", hp.PRIMARY_ANALYSIS)
    with pytest.raises(FileExistsError):                              # exist_ok=False
        run(cfg, tmp_path / "out", "--cohorts", "breast", "--analyses", hp.PRIMARY_ANALYSIS)
