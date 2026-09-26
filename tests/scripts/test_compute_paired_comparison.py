from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

_MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "compute_paired_comparison.py"
_spec = importlib.util.spec_from_file_location("compute_paired_comparison_for_test", _MODULE_PATH)
cpc = importlib.util.module_from_spec(_spec)
sys.modules["compute_paired_comparison_for_test"] = cpc
_spec.loader.exec_module(cpc)  # type: ignore[union-attr]


FIELDS = ("benchmark_id", "task_id", "evaluator_id", "experiment_id", "variant_id", "representation_id",
          "cohort", "split_or_fold", "slide_id", "patient_id", "y_true", "y_score", "y_pred")


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _base_rows(*, representation_id: str, scores: list[float], n: int = 20) -> list[dict]:
    rows = []
    for i in range(n):
        label = "a" if i < n // 2 else "b"
        rows.append({
            "benchmark_id": "external_v1", "task_id": "kras_mutation", "evaluator_id": "strict_linear_probe",
            "experiment_id": "exp1", "variant_id": representation_id, "representation_id": representation_id,
            "cohort": "TCGA->CPTAC", "split_or_fold": "test",
            "slide_id": f"slide_{i}", "patient_id": f"patient_{i}",
            "y_true": label, "y_score": scores[i], "y_pred": label,
        })
    return rows


def test_paired_comparison_succeeds_on_matching_identities(tmp_path: Path) -> None:
    import numpy as np

    rng = np.random.default_rng(0)
    n = 20
    labels_num = [0 if i < n // 2 else 1 for i in range(n)]
    ff_scores = [float(rng.normal(loc=l * 0.3, scale=1.0)) for l in labels_num]
    ee_scores = [float(rng.normal(loc=l * 2.0, scale=1.0)) for l in labels_num]
    ff_rows = _base_rows(representation_id="full_tile__full_wsi", scores=ff_scores, n=n)
    ee_rows = _base_rows(representation_id="eaf_final", scores=ee_scores, n=n)
    ff_path, ee_path = tmp_path / "ff.csv", tmp_path / "ee.csv"
    _write_csv(ff_path, ff_rows)
    _write_csv(ee_path, ee_rows)

    result = cpc.compute_paired_comparison(ff_path, ee_path, n_bootstrap=100, seed=42)
    assert result["n_slides"] == n
    assert result["auroc"]["delta"] > 0  # EE stronger signal by construction


def test_paired_comparison_rejects_mismatched_labels(tmp_path: Path) -> None:
    ff_rows = _base_rows(representation_id="full_tile__full_wsi", scores=[0.1] * 20, n=20)
    ee_rows = _base_rows(representation_id="eaf_final", scores=[0.2] * 20, n=20)
    ee_rows[0]["y_true"] = "b" if ee_rows[0]["y_true"] == "a" else "a"
    ff_path, ee_path = tmp_path / "ff.csv", tmp_path / "ee.csv"
    _write_csv(ff_path, ff_rows)
    _write_csv(ee_path, ee_rows)
    with pytest.raises(cpc.PredictionFileMismatchError):
        cpc.compute_paired_comparison(ff_path, ee_path)


def test_paired_comparison_rejects_mismatched_sample_ids(tmp_path: Path) -> None:
    ff_rows = _base_rows(representation_id="full_tile__full_wsi", scores=[0.1] * 20, n=20)
    ee_rows = _base_rows(representation_id="eaf_final", scores=[0.2] * 20, n=20)
    ee_rows[0]["slide_id"] = "extra_slide_not_in_ff"
    ff_path, ee_path = tmp_path / "ff.csv", tmp_path / "ee.csv"
    _write_csv(ff_path, ff_rows)
    _write_csv(ee_path, ee_rows)
    with pytest.raises(cpc.PredictionFileMismatchError):
        cpc.compute_paired_comparison(ff_path, ee_path)


def test_paired_comparison_rejects_duplicate_sample_keys(tmp_path: Path) -> None:
    ff_rows = _base_rows(representation_id="full_tile__full_wsi", scores=[0.1] * 20, n=20)
    ff_rows.append(dict(ff_rows[0]))  # duplicate slide_id
    ee_rows = _base_rows(representation_id="eaf_final", scores=[0.2] * 20, n=20)
    ff_path, ee_path = tmp_path / "ff.csv", tmp_path / "ee.csv"
    _write_csv(ff_path, ff_rows)
    _write_csv(ee_path, ee_rows)
    with pytest.raises(cpc.PredictionFileMismatchError):
        cpc.compute_paired_comparison(ff_path, ee_path)


def test_paired_comparison_rejects_nan_score(tmp_path: Path) -> None:
    ff_rows = _base_rows(representation_id="full_tile__full_wsi", scores=[0.1] * 20, n=20)
    ff_rows[0]["y_score"] = "nan"
    ee_rows = _base_rows(representation_id="eaf_final", scores=[0.2] * 20, n=20)
    ff_path, ee_path = tmp_path / "ff.csv", tmp_path / "ee.csv"
    _write_csv(ff_path, ff_rows)
    _write_csv(ee_path, ee_rows)
    with pytest.raises(cpc.PredictionFileMismatchError):
        cpc.compute_paired_comparison(ff_path, ee_path)


def test_paired_comparison_rejects_task_metadata_mismatch(tmp_path: Path) -> None:
    ff_rows = _base_rows(representation_id="full_tile__full_wsi", scores=[0.1] * 20, n=20)
    ee_rows = _base_rows(representation_id="eaf_final", scores=[0.2] * 20, n=20)
    for r in ee_rows:
        r["task_id"] = "different_task"
    ff_path, ee_path = tmp_path / "ff.csv", tmp_path / "ee.csv"
    _write_csv(ff_path, ff_rows)
    _write_csv(ee_path, ee_rows)
    with pytest.raises(cpc.PredictionFileMismatchError):
        cpc.compute_paired_comparison(ff_path, ee_path)


def test_paired_comparison_rejects_zero_scored_rows(tmp_path: Path) -> None:
    ff_path, ee_path = tmp_path / "ff.csv", tmp_path / "ee.csv"
    _write_csv(ff_path, [])
    _write_csv(ee_path, _base_rows(representation_id="eaf_final", scores=[0.2] * 20, n=20))
    with pytest.raises(cpc.PredictionFileMismatchError):
        cpc.compute_paired_comparison(ff_path, ee_path)
