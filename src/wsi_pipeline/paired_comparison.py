"""Paired FF-vs-EE(eaf_final) comparison tooling (Phase 2A, Section 8).

Plumbing only -- computes delta metrics + bootstrap CIs given already-scored
predictions for both representations; never runs a model itself. Refuses
(raises) rather than silently comparing incompatible runs: same task, same
evaluation slide/patient set, same folds, same labels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class PairedComparisonError(ValueError):
    pass


@dataclass(frozen=True)
class PairedPrediction:
    patient_id: str
    y_true: int
    y_score_a: float
    y_score_b: float


def _check_paired(a_ids: list[str], a_folds: list[str], a_labels: list, b_ids: list[str], b_folds: list[str], b_labels: list) -> None:
    if set(a_ids) != set(b_ids):
        only_a = sorted(set(a_ids) - set(b_ids))[:5]
        only_b = sorted(set(b_ids) - set(a_ids))[:5]
        raise PairedComparisonError(
            f"paired comparison requires identical evaluation slide/patient sets; "
            f"mismatch (sample only in A: {only_a}, only in B: {only_b})"
        )
    order_a = {i: idx for idx, i in enumerate(a_ids)}
    order_b = {i: idx for idx, i in enumerate(b_ids)}
    for pid in a_ids:
        if a_folds[order_a[pid]] != b_folds[order_b[pid]]:
            raise PairedComparisonError(f"paired comparison requires identical fold assignment; mismatch at {pid!r}")
        if a_labels[order_a[pid]] != b_labels[order_b[pid]]:
            raise PairedComparisonError(f"paired comparison requires identical labels; mismatch at {pid!r}")


def build_paired_predictions(
    *,
    ids_a: list[str], folds_a: list[str], labels_a: list, scores_a: list[float],
    ids_b: list[str], folds_b: list[str], labels_b: list, scores_b: list[float],
) -> list[PairedPrediction]:
    _check_paired(ids_a, folds_a, labels_a, ids_b, folds_b, labels_b)
    score_b_by_id = dict(zip(ids_b, scores_b))
    return [
        PairedPrediction(patient_id=pid, y_true=int(label), y_score_a=float(score), y_score_b=float(score_b_by_id[pid]))
        for pid, label, score in zip(ids_a, labels_a, scores_a)
    ]


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y_true, y_score))


def _auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y_true, y_score))


@dataclass(frozen=True)
class DeltaMetricResult:
    metric: str
    value_a: float
    value_b: float
    delta: float
    ci_low: float
    ci_high: float
    n_bootstrap: int
    unit: str = "patient"


def paired_delta_metric(
    predictions: list[PairedPrediction], *, metric: str = "auroc", n_bootstrap: int = 2000, seed: int = 42
) -> DeltaMetricResult:
    """delta = metric(B) - metric(A), i.e. EE - FF when B=eaf_final/EE,
    A=full_tile__full_wsi/FF. Resampling unit is the patient (one row per
    `PairedPrediction`, already one row per patient/case by construction of
    `build_paired_predictions` -- never per duplicated slide)."""
    if metric not in ("auroc", "auprc"):
        raise ValueError(f"unsupported metric={metric!r}")
    fn = _auroc if metric == "auroc" else _auprc

    y_true = np.array([p.y_true for p in predictions])
    if len(set(y_true.tolist())) < 2:
        raise PairedComparisonError("paired delta requires both classes present in y_true")
    score_a = np.array([p.y_score_a for p in predictions])
    score_b = np.array([p.y_score_b for p in predictions])

    value_a = fn(y_true, score_a)
    value_b = fn(y_true, score_b)
    delta = value_b - value_a

    rng = np.random.default_rng(seed)
    n = len(predictions)
    deltas = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(set(yt.tolist())) < 2:
            deltas[i] = np.nan
            continue
        deltas[i] = fn(yt, score_b[idx]) - fn(yt, score_a[idx])
    deltas = deltas[~np.isnan(deltas)]
    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5]) if len(deltas) else (np.nan, np.nan)

    return DeltaMetricResult(metric=metric, value_a=value_a, value_b=value_b, delta=delta, ci_low=float(ci_low), ci_high=float(ci_high), n_bootstrap=len(deltas))


@dataclass(frozen=True)
class PairedSurvivalPrediction:
    patient_id: str
    event: int
    time: float
    risk_score_a: float
    risk_score_b: float


def paired_delta_cindex(predictions: list[PairedSurvivalPrediction], *, n_bootstrap: int = 2000, seed: int = 42) -> DeltaMetricResult:
    from lifelines.utils import concordance_index as _cindex  # type: ignore

    event = np.array([p.event for p in predictions])
    time = np.array([p.time for p in predictions])
    risk_a = np.array([p.risk_score_a for p in predictions])
    risk_b = np.array([p.risk_score_b for p in predictions])

    value_a = float(_cindex(time, -risk_a, event))
    value_b = float(_cindex(time, -risk_b, event))
    delta = value_b - value_a

    rng = np.random.default_rng(seed)
    n = len(predictions)
    deltas = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        try:
            deltas[i] = _cindex(time[idx], -risk_b[idx], event[idx]) - _cindex(time[idx], -risk_a[idx], event[idx])
        except Exception:
            deltas[i] = np.nan
    deltas = deltas[~np.isnan(deltas)]
    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5]) if len(deltas) else (np.nan, np.nan)
    return DeltaMetricResult(metric="cindex", value_a=value_a, value_b=value_b, delta=delta, ci_low=float(ci_low), ci_high=float(ci_high), n_bootstrap=len(deltas))
