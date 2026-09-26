"""Real paired FF-vs-EE comparison driver (Phase 2A, Section 8/9).

Consumes TWO persisted per-sample prediction files (one from a
`full_tile__full_wsi` / FF run, one from an `eaf_final` / EE run --
`evaluate_wsi_downstream.py`'s `predictions.parquet`/`predictions.csv`,
schema in `PREDICTION_FIELDS`) for the SAME task/evaluator, and computes a
patient-clustered bootstrap comparison of AUROC/AUPRC between them.

BEFORE bootstrapping, requires EXACT agreement between the two files on:
benchmark_id, task_id, evaluator_id, test cohort, the slide_id set, the
patient_id set, and y_true per matching slide_id. FF and EE y_scores may
(and are expected to) differ -- that is the entire point of the comparison
-- but identities/labels must match exactly. Any mismatch raises; this
script never silently intersects/subsets two files that disagree.

This script does not run a model or a classifier -- it only consumes
already-scored prediction files and reports deltas. See
`src/wsi_pipeline/paired_comparison.py::paired_delta_metric_patient_clustered`
for the resampling mechanics this delegates to.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline.paired_comparison import (  # noqa: E402
    PairedComparisonError,
    SlidePrediction,
    paired_delta_metric_patient_clustered,
)


class PredictionFileMismatchError(PairedComparisonError):
    pass


def load_predictions(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"prediction file not found: {path}")
    if path.suffix == ".parquet":
        import pandas as pd

        df = pd.read_parquet(path)
        return df.to_dict("records")
    import csv

    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _require_single_value(rows: list[dict], field: str, *, label: str) -> str:
    values = {str(r[field]) for r in rows}
    if len(values) != 1:
        raise PredictionFileMismatchError(f"{label} prediction file has non-unique {field!r}: {sorted(values)}")
    return next(iter(values))


def _validate_and_pair(ff_rows: list[dict], ee_rows: list[dict]) -> list[SlidePrediction]:
    if not ff_rows:
        raise PredictionFileMismatchError("FF prediction file has zero scored rows")
    if not ee_rows:
        raise PredictionFileMismatchError("EE prediction file has zero scored rows")

    for label, rows in (("FF", ff_rows), ("EE", ee_rows)):
        seen: set[str] = set()
        for r in rows:
            sid = str(r["slide_id"])
            if sid in seen:
                raise PredictionFileMismatchError(f"{label} prediction file has a duplicate slide_id={sid!r}")
            seen.add(sid)
            score = float(r["y_score"])
            if not np.isfinite(score):
                raise PredictionFileMismatchError(f"{label} prediction file has a NaN/Inf y_score at slide_id={sid!r}")
            if not r.get("patient_id"):
                raise PredictionFileMismatchError(f"{label} prediction file is missing patient_id at slide_id={sid!r}")

    for field in ("benchmark_id", "task_id", "evaluator_id", "cohort"):
        ff_value = _require_single_value(ff_rows, field, label="FF")
        ee_value = _require_single_value(ee_rows, field, label="EE")
        if ff_value != ee_value:
            raise PredictionFileMismatchError(
                f"{field} mismatch between FF ({ff_value!r}) and EE ({ee_value!r}) -- refusing to compare"
            )

    ff_by_slide = {str(r["slide_id"]): r for r in ff_rows}
    ee_by_slide = {str(r["slide_id"]): r for r in ee_rows}
    ff_slides, ee_slides = set(ff_by_slide), set(ee_by_slide)
    if ff_slides != ee_slides:
        only_ff = sorted(ff_slides - ee_slides)[:10]
        only_ee = sorted(ee_slides - ff_slides)[:10]
        raise PredictionFileMismatchError(
            f"FF/EE slide_id sets do not match (only in FF: {only_ff}, only in EE: {only_ee})"
        )

    ff_patients = {str(r["patient_id"]) for r in ff_rows}
    ee_patients = {str(r["patient_id"]) for r in ee_rows}
    if ff_patients != ee_patients:
        raise PredictionFileMismatchError(
            f"FF/EE patient_id sets do not match (only in FF: {sorted(ff_patients - ee_patients)[:10]}, "
            f"only in EE: {sorted(ee_patients - ff_patients)[:10]})"
        )

    paired: list[SlidePrediction] = []
    for sid in sorted(ff_slides):
        ff_row, ee_row = ff_by_slide[sid], ee_by_slide[sid]
        if str(ff_row["y_true"]) != str(ee_row["y_true"]):
            raise PredictionFileMismatchError(
                f"y_true mismatch at slide_id={sid!r}: FF={ff_row['y_true']!r} EE={ee_row['y_true']!r}"
            )
        if str(ff_row["patient_id"]) != str(ee_row["patient_id"]):
            raise PredictionFileMismatchError(
                f"patient_id mismatch at slide_id={sid!r}: FF={ff_row['patient_id']!r} EE={ee_row['patient_id']!r}"
            )
        # Positive-class label is whichever label sorts second in this row's
        # own label set; both files already agree on y_true so a fixed
        # encoding just needs to be consistent within a call.
        paired.append(SlidePrediction(
            slide_id=sid, patient_id=str(ff_row["patient_id"]), y_true=None,  # filled below
            y_score_a=float(ff_row["y_score"]), y_score_b=float(ee_row["y_score"]),
        ))
    return paired


def _encode_binary_labels(ff_rows: list[dict], paired: list[SlidePrediction]) -> list[SlidePrediction]:
    labels = sorted({str(r["y_true"]) for r in ff_rows})
    if len(labels) != 2:
        raise PredictionFileMismatchError(f"paired comparison requires a binary y_true; got labels={labels}")
    ff_by_slide = {str(r["slide_id"]): r for r in ff_rows}
    positive = labels[1]
    return [
        SlidePrediction(
            slide_id=p.slide_id, patient_id=p.patient_id,
            y_true=int(str(ff_by_slide[p.slide_id]["y_true"]) == positive),
            y_score_a=p.y_score_a, y_score_b=p.y_score_b,
        )
        for p in paired
    ]


def compute_paired_comparison(
    ff_path: Path, ee_path: Path, *, n_bootstrap: int = 2000, seed: int = 42,
) -> dict:
    ff_rows = load_predictions(ff_path)
    ee_rows = load_predictions(ee_path)
    paired = _validate_and_pair(ff_rows, ee_rows)
    paired = _encode_binary_labels(ff_rows, paired)

    auroc = paired_delta_metric_patient_clustered(paired, metric="auroc", n_bootstrap=n_bootstrap, seed=seed)
    auprc = paired_delta_metric_patient_clustered(paired, metric="auprc", n_bootstrap=n_bootstrap, seed=seed)

    return {
        "benchmark_id": _require_single_value(ff_rows, "benchmark_id", label="FF"),
        "task_id": _require_single_value(ff_rows, "task_id", label="FF"),
        "evaluator_id": _require_single_value(ff_rows, "evaluator_id", label="FF"),
        "cohort": _require_single_value(ff_rows, "cohort", label="FF"),
        "n_slides": len(paired),
        "n_patients": len({p.patient_id for p in paired}),
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "auroc": {
            "ff": auroc.value_a, "ee": auroc.value_b, "delta": auroc.delta,
            "ci_low": auroc.ci_low, "ci_high": auroc.ci_high,
            "n_valid_replicates": auroc.n_valid, "n_skipped_replicates": auroc.n_skipped,
        },
        "auprc": {
            "ff": auprc.value_a, "ee": auprc.value_b, "delta": auprc.delta,
            "ci_low": auprc.ci_low, "ci_high": auprc.ci_high,
            "n_valid_replicates": auprc.n_valid, "n_skipped_replicates": auprc.n_skipped,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ff-predictions", type=Path, required=True, help="full_tile__full_wsi predictions.parquet/csv")
    parser.add_argument("--ee-predictions", type=Path, required=True, help="eaf_final predictions.parquet/csv")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    result = compute_paired_comparison(
        args.ff_predictions, args.ee_predictions, n_bootstrap=args.n_bootstrap, seed=args.seed,
    )
    text = json.dumps(result, indent=2)
    print(text)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
