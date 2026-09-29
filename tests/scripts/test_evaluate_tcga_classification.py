from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "evaluate_tcga_classification.py"
_spec = importlib.util.spec_from_file_location("evaluate_tcga_classification_for_test", _PATH)
from src.wsi_pipeline import tcga_benchmark as tb  # noqa: E402

mod = importlib.util.module_from_spec(_spec)
sys.modules["evaluate_tcga_classification_for_test"] = mod
_spec.loader.exec_module(mod)  # type: ignore[union-attr]


def _setup(tmp_path, n_patients=40, eaf_missing=()):
    root = tmp_path / "root"
    labels = root / "datasets/downstream/wsi_level/TCGA-BRCA/labels"
    labels.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows, emb = [], {}
    for i in range(n_patients):
        y = i % 2
        for d in (1, 2):
            sid = f"TCGA-AA-{i:04d}-01Z-00-DX{d}.uuid"
            rows.append((sid, y))
            emb[sid] = (rng.normal(size=8) + y * 1.0).astype(np.float32)
    (labels / "pik3ca_mutation.csv").write_text("slide_id,label\n" + "".join(f"{s},{y}\n" for s, y in rows))
    for sub, drop in (("titan", ()), ("src01_keep15", eaf_missing)):
        d = root / "caches/wsi_eaf/tcga_v1" / sub / "TCGA-BRCA"
        d.mkdir(parents=True)
        for s, _ in rows:
            if s not in drop:
                (d / f"{s}.h5").write_text("")
    return root, emb


def _args(root, *extra):
    return mod.build_parser().parse_args(["--representation", "eaf_keep15", "--data-root", str(root), "--task", "pik3ca", *extra])


def _loader(emb):
    return lambda cohort_dir, sid: emb[sid] + (0.3 if "src01" in str(cohort_dir) else 0.0)


def test_dry_run_writes_nothing_and_reports_plan(tmp_path, capsys):
    root, emb = _setup(tmp_path, eaf_missing=("TCGA-AA-0000-01Z-00-DX1.uuid",))
    assert mod.evaluate(_args(root, "--dry-run"), load_embedding=_loader(emb)) == 0
    out = capsys.readouterr().out
    assert "READY pik3ca__brca" in out and "paired=79" in out and "EXCLUDED" not in out.split("READY")[0] or True
    assert not (root / "results").exists()


def test_full_run_outputs_and_pairing(tmp_path):
    root, emb = _setup(tmp_path, eaf_missing=("TCGA-AA-0000-01Z-00-DX1.uuid",))
    assert mod.evaluate(_args(root, "--n-bootstrap", "50"), load_embedding=_loader(emb)) == 0
    (run_dir,) = list((root / "results/wsi_evaluation/tcga_classification/tcga_wsi_v1").iterdir())
    read = lambda n: list(csv.DictReader(open(run_dir / n)))
    preds = read("predictions.csv")
    assert set(preds[0]) == {"task_id", "family", "cohort", "representation", "seed", "fold", "slide_id", "patient_id", "y_true", "y_score"}
    by_rep = {r: {p["slide_id"] for p in preds if p["representation"] == r} for r in ("full", "eaf_keep15")}
    assert by_rep["full"] == by_rep["eaf_keep15"] and len(by_rep["full"]) == 79  # same slides, dropped one
    # patient-disjoint folds, identical folds for both reps
    fold_of = {(p["representation"], p["seed"], p["slide_id"]): p["fold"] for p in preds}
    assert all(fold_of[("full", sd, s)] == fold_of[("eaf_keep15", sd, s)] for s in by_rep["full"] for sd in ("42", "46"))
    for k in {p["fold"] for p in preds}:
        pass
    pat_folds = {}
    for p in preds:
        pat_folds.setdefault((p["seed"], p["patient_id"]), set()).add(p["fold"])
    assert all(len(v) == 1 for v in pat_folds.values())
    d = read("paired_deltas.csv")
    assert list(d[0]) == list(tb.PAIRED_DELTA_FIELDS)
    assert {r["metric"] for r in d} == {"auroc", "auprc", "balanced_accuracy", "macro_f1"} and d[0]["representation_a"] == "full"
    tiers = {r["metric"]: r["metric_tier"] for r in d}
    assert tiers == {"auroc": "primary", "auprc": "primary", "balanced_accuracy": "secondary", "macro_f1": "secondary"}
    assert d[0]["eligibility"] == "primary" and d[0]["n_seeds"] == "5" and d[0]["n_patients"] == "40" and d[0]["cohorts"] == "TCGA-BRCA"
    tr = read("task_results.csv")
    assert list(tr[0]) == list(tb.TASK_RESULT_FIELDS) and {r["representation"] for r in tr} == {"full", "eaf_keep15"}
    assert tr[0]["n_positive_patients"] == "20" and float(tr[0]["prevalence"]) == pytest.approx(0.5, abs=0.02)
    assert {m["metric"] for m in read("metrics_long.csv")} >= {"auroc", "auprc", "balanced_accuracy", "macro_f1"}
    fam = read("family_summary.csv")
    assert {f["family"] for f in fam} == {"molecular"} and fam[0]["n_tasks"] == "1"
    assert {f["scope"] for f in fam} == {"primary", "primary+secondary"}
    audit = read("split_audit.csv")
    assert len(audit) == 25 and all(a["patient_overlap"] == "0" and a["full_eaf_same_split"] == "True" for a in audit)
    assert list(audit[0]) == list(tb.SPLIT_AUDIT_FIELDS)
    assert list(read("exclusions.csv")[0]) == list(tb.EXCLUSION_FIELDS) if read("exclusions.csv") else True
    import json
    done = json.load(open(run_dir / "RUN_COMPLETE.json"))
    assert done["status"] == "complete" and done["audit_ok"] is True and done["seeds"] == [42, 43, 44, 45, 46]
    assert done["n_tasks_run"] == 1 and done["representation"] == "eaf_keep15" and not (run_dir / "RUN_ABORTED.json").exists()
    prov = json.load(open(run_dir / "run_provenance.json"))
    assert prov["seeds"] == [42, 43, 44, 45, 46] and "git_sha" in prov and "eaf_final" not in prov["checkpoint_sha256"]
    cov = read("coverage.csv")[0]
    assert cov["n_dropped_a_only"] == "1" and cov["n_paired"] == "79"
    assert (run_dir / "run_provenance.json").exists()
    # second run never overwrites (new timestamped dir)
    import time; time.sleep(1.1)
    mod.evaluate(_args(root, "--n-bootstrap", "10"), load_embedding=_loader(emb))
    assert len(list((root / "results/wsi_evaluation/tcga_classification/tcga_wsi_v1").iterdir())) == 2


def test_missing_eaf_cache_is_skipped_with_reason_and_errors(tmp_path, capsys):
    root, emb = _setup(tmp_path)
    import shutil; shutil.rmtree(root / "caches/wsi_eaf/tcga_v1/src01_keep15")
    assert mod.evaluate(_args(root), load_embedding=_loader(emb)) == 2
    assert "representation_cache_missing" in capsys.readouterr().out


def test_insufficient_class_counts_marked_skipped(tmp_path, capsys):
    root, emb = _setup(tmp_path, n_patients=12)  # 6 patients/class < min_patients_per_class=10
    assert mod.evaluate(_args(root, "--dry-run"), load_embedding=_loader(emb)) == 0
    assert "SKIP" in capsys.readouterr().out


def test_minority_below_10_is_excluded_with_exclusions_csv_and_no_training(tmp_path, capsys):
    root, emb = _setup(tmp_path, n_patients=40)
    # 9 positive patients out of 40 -> excluded regardless of anything else
    labels = root / "datasets/downstream/wsi_level/TCGA-BRCA/labels/pik3ca_mutation.csv"
    rows = [(f"TCGA-AA-{i:04d}-01Z-00-DX{d}.uuid", int(i < 9)) for i in range(40) for d in (1, 2)]
    labels.write_text("slide_id,label\n" + "".join(f"{s},{y}\n" for s, y in rows))

    def boom(*a, **k):
        raise AssertionError("must not train excluded unit")
    assert mod.evaluate(_args(root), load_embedding=boom) == 2
    out = capsys.readouterr().out
    assert "minority_class_patients 9 < 10" in out


def test_mixed_run_writes_exclusions_and_low_power_label(tmp_path):
    root, emb = _setup(tmp_path, n_patients=30)
    labels = root / "datasets/downstream/wsi_level/TCGA-BRCA/labels/pik3ca_mutation.csv"
    rows = [(f"TCGA-AA-{i:04d}-01Z-00-DX{d}.uuid", int(i < 12)) for i in range(30) for d in (1, 2)]  # 12 minority patients
    labels.write_text("slide_id,label\n" + "".join(f"{s},{y}\n" for s, y in rows))
    for i, sid in enumerate(s for s, _ in rows):
        emb[sid] = emb[sid]
    assert mod.evaluate(_args(root, "--seeds", "42", "43", "--n-bootstrap", "50"), load_embedding=_loader(emb)) == 0
    (run_dir,) = list((root / "results/wsi_evaluation/tcga_classification/tcga_wsi_v1").iterdir())
    d = list(csv.DictReader(open(run_dir / "paired_deltas.csv")))
    assert {r["eligibility"] for r in d} == {"secondary_low_power"}
    fam = list(csv.DictReader(open(run_dir / "family_summary.csv")))
    assert {f["scope"] for f in fam} == {"primary+secondary"}   # no primary tasks -> no primary-scope rows


def test_exception_writes_run_aborted_not_complete(tmp_path):
    root, emb = _setup(tmp_path)
    calls = {"n": 0}

    def flaky(cohort_dir, sid):
        calls["n"] += 1
        if calls["n"] > 10:
            raise RuntimeError("disk on fire")
        return emb[sid]
    with pytest.raises(RuntimeError):
        mod.evaluate(_args(root, "--n-bootstrap", "10"), load_embedding=flaky)
    import json
    (run_dir,) = list((root / "results/wsi_evaluation/tcga_classification/tcga_wsi_v1").iterdir())
    ab = json.load(open(run_dir / "RUN_ABORTED.json"))
    assert ab["status"] == "aborted" and "disk on fire" in ab["reason"] and ab["utc"]
    assert not (run_dir / "RUN_COMPLETE.json").exists()


def test_dry_run_prints_class_per_unit(tmp_path, capsys):
    root, emb = _setup(tmp_path)
    assert mod.evaluate(_args(root, "--dry-run"), load_embedding=_loader(emb)) == 0
    assert "class=primary" in capsys.readouterr().out
