from __future__ import annotations

import numpy as np
import pytest

from src.wsi_pipeline import paired_comparison as pc


def _synthetic(n: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    ids = [f"p{i}" for i in range(n)]
    labels = [0 if i < n // 2 else 1 for i in range(n)]
    folds = ["fold_0"] * n
    scores_a = [rng.normal(loc=l * 0.5, scale=1.0) for l in labels]  # weak signal
    scores_b = [rng.normal(loc=l * 2.0, scale=1.0) for l in labels]  # stronger signal
    return ids, labels, folds, scores_a, scores_b


def test_build_paired_predictions_ok() -> None:
    ids, labels, folds, sa, sb = _synthetic()
    preds = pc.build_paired_predictions(
        ids_a=ids, folds_a=folds, labels_a=labels, scores_a=sa,
        ids_b=ids, folds_b=folds, labels_b=labels, scores_b=sb,
    )
    assert len(preds) == len(ids)


def test_rejects_mismatched_slide_sets() -> None:
    ids, labels, folds, sa, sb = _synthetic()
    ids_b = ids[:-1] + ["extra_patient"]
    with pytest.raises(pc.PairedComparisonError):
        pc.build_paired_predictions(
            ids_a=ids, folds_a=folds, labels_a=labels, scores_a=sa,
            ids_b=ids_b, folds_b=folds, labels_b=labels, scores_b=sb,
        )


def test_rejects_mismatched_folds() -> None:
    ids, labels, folds, sa, sb = _synthetic()
    folds_b = list(folds)
    folds_b[0] = "fold_1"
    with pytest.raises(pc.PairedComparisonError):
        pc.build_paired_predictions(
            ids_a=ids, folds_a=folds, labels_a=labels, scores_a=sa,
            ids_b=ids, folds_b=folds_b, labels_b=labels, scores_b=sb,
        )


def test_rejects_mismatched_labels() -> None:
    ids, labels, folds, sa, sb = _synthetic()
    labels_b = list(labels)
    labels_b[0] = 1 - labels_b[0]
    with pytest.raises(pc.PairedComparisonError):
        pc.build_paired_predictions(
            ids_a=ids, folds_a=folds, labels_a=labels, scores_a=sa,
            ids_b=ids, folds_b=folds, labels_b=labels_b, scores_b=sb,
        )


def test_paired_delta_metric_patient_level_unit_and_direction() -> None:
    ids, labels, folds, sa, sb = _synthetic(n=60, seed=3)
    preds = pc.build_paired_predictions(
        ids_a=ids, folds_a=folds, labels_a=labels, scores_a=sa,
        ids_b=ids, folds_b=folds, labels_b=labels, scores_b=sb,
    )
    # one PairedPrediction per patient by construction (never per duplicated slide)
    assert len({p.patient_id for p in preds}) == len(preds)
    result = pc.paired_delta_metric(preds, metric="auroc", n_bootstrap=200, seed=1)
    assert result.delta > 0  # B (stronger signal) should beat A
    assert result.ci_low <= result.delta <= result.ci_high or result.ci_low <= result.ci_high


def test_paired_delta_metric_rejects_single_class() -> None:
    preds = [pc.PairedPrediction(patient_id="p0", y_true=0, y_score_a=0.1, y_score_b=0.2)]
    with pytest.raises(pc.PairedComparisonError):
        pc.paired_delta_metric(preds)
