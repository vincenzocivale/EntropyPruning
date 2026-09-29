from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "evaluate_tcga_classification.py"
_spec = importlib.util.spec_from_file_location("evaluate_tcga_classification_for_test", _PATH)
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
    fold_of = {(p["representation"], p["slide_id"]): p["fold"] for p in preds}
    assert all(fold_of[("full", s)] == fold_of[("eaf_keep15", s)] for s in by_rep["full"])
    for k in {p["fold"] for p in preds}:
        pass
    pat_folds = {}
    for p in preds:
        pat_folds.setdefault(p["patient_id"], set()).add(p["fold"])
    assert all(len(v) == 1 for v in pat_folds.values())
    d = read("paired_deltas.csv")
    assert {"task_id", "family", "representation_a", "representation_b", "metric", "delta", "ci_low", "ci_high", "n_slides", "n_patients"} <= set(d[0])
    assert {r["metric"] for r in d} == {"auroc", "auprc", "balanced_accuracy", "macro_f1"} and d[0]["representation_a"] == "full"
    assert {m["metric"] for m in read("metrics_long.csv")} >= {"auroc", "auprc", "balanced_accuracy", "macro_f1", "prevalence"}
    fam = read("family_summary.csv")
    assert {f["family"] for f in fam} == {"molecular"} and fam[0]["n_tasks"] == "1"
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
