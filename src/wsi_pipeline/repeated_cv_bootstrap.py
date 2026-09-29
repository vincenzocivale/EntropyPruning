"""Patient-clustered paired bootstrap for REPEATED grouped CV (several seeds).

Unlike calling `paired_comparison.paired_delta_metric_patient_clustered` once
per seed (pseudo-replication), each bootstrap replicate here draws ONE
patient resample, shared by every seed and both representations, computes the
metric delta per seed on that resample and AVERAGES it over seeds. The CI is
the percentile interval of those seed-averaged deltas.

Fully vectorized: a replicate is a vector of patient multiplicities, so every
metric is a weighted statistic of the fixed per-seed scores (tie-aware
rank-based AUROC, sklearn-equivalent average precision, weighted confusion
matrices). Point estimates use the original (non-resampled) data.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.wsi_pipeline.paired_comparison import PairedComparisonError

METRICS = ("auroc", "auprc", "balanced_accuracy", "macro_f1")
THRESHOLD = 0.5


@dataclass(frozen=True)
class RepeatedCvDeltaResult:
    metric: str
    mean_a: float            # mean over seeds of the original-data metric
    mean_b: float
    delta_mean: float        # mean_b - mean_a
    sd_delta_across_seeds: float
    ci_low: float
    ci_high: float
    n_seeds: int
    n_bootstrap: int         # requested replicates
    n_valid: int
    n_skipped: int
    replicate_deltas: np.ndarray | None = None  # seed-averaged deltas (valid replicates only)


def draw_patient_weights(n_patients: int, n_bootstrap: int, rng: np.random.Generator) -> np.ndarray:
    """(B, P) patient multiplicities; each row sums to P (P draws with replacement)."""
    draws = rng.integers(0, n_patients, size=(n_bootstrap, n_patients))
    counts = np.zeros((n_bootstrap, n_patients), dtype=np.float64)
    rows = np.repeat(np.arange(n_bootstrap), n_patients)
    np.add.at(counts, (rows, draws.ravel()), 1.0)
    return counts


def _group_starts(sorted_scores: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.flatnonzero(np.diff(sorted_scores) != 0) + 1])


def weighted_metrics(y: np.ndarray, score: np.ndarray, W: np.ndarray, metrics: Sequence[str] = METRICS) -> dict[str, np.ndarray]:
    """Metrics of the weighted sample for each row of W (B, n) of slide weights.
    Rows lacking either class give NaN. Ties in score are handled exactly."""
    y = np.asarray(y).astype(int)
    out: dict[str, np.ndarray] = {}
    wp = W @ (y == 1).astype(float)
    wn = W @ (y == 0).astype(float)
    valid = (wp > 0) & (wn > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        if "auroc" in metrics or "auprc" in metrics:
            order = np.argsort(score, kind="stable")
            ss = score[order]
            starts = _group_starts(ss)
            Ws = W[:, order]
            ys = y[order]
            pos_g = np.add.reduceat(Ws * (ys == 1), starts, axis=1)
            neg_g = np.add.reduceat(Ws * (ys == 0), starts, axis=1)
            if "auroc" in metrics:
                neg_below = np.cumsum(neg_g, axis=1) - neg_g
                out["auroc"] = (pos_g * (neg_below + 0.5 * neg_g)).sum(1) / (wp * wn)
            if "auprc" in metrics:
                # descending thresholds == reverse of ascending groups
                pr, nr = pos_g[:, ::-1], neg_g[:, ::-1]
                tp, fp = np.cumsum(pr, axis=1), np.cumsum(nr, axis=1)
                prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
                out["auprc"] = (pr / wp[:, None] * prec).sum(1)
        if "balanced_accuracy" in metrics or "macro_f1" in metrics:
            pred = score >= THRESHOLD
            tp = W @ ((y == 1) & pred)
            fn = W @ ((y == 1) & ~pred)
            tn = W @ ((y == 0) & ~pred)
            fp = W @ ((y == 0) & pred)
            if "balanced_accuracy" in metrics:
                out["balanced_accuracy"] = 0.5 * (tp / (tp + fn) + tn / (tn + fp))
            if "macro_f1" in metrics:
                f1p = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
                f1n = np.where(2 * tn + fn + fp > 0, 2 * tn / (2 * tn + fn + fp), 0.0)
                out["macro_f1"] = 0.5 * (f1p + f1n)
    for k in out:
        out[k] = np.where(valid, out[k], np.nan)
    return out


def paired_delta_repeated_cv_patient_clustered(
    y: np.ndarray, patients: Sequence, scores_a: np.ndarray, scores_b: np.ndarray, *,
    metrics: Sequence[str] = METRICS, n_bootstrap: int = 2000, seed: int = 42, chunk: int = 500,
    return_replicates: bool = False,
) -> dict[str, RepeatedCvDeltaResult]:
    """y: (n,) labels; patients: (n,) patient id per slide; scores_a/b: (S, n)
    out-of-fold scores of the two representations for S seeds over the SAME
    n slides. delta = metric(b) - metric(a)."""
    y = np.asarray(y).astype(int)
    scores_a, scores_b = np.atleast_2d(np.asarray(scores_a, float)), np.atleast_2d(np.asarray(scores_b, float))
    n = len(y)
    if scores_a.shape != scores_b.shape or scores_a.shape[1] != n or len(patients) != n:
        raise PairedComparisonError("scores_a/scores_b must be (n_seeds, n_slides) matching y and patients")
    if not np.isfinite(scores_a).all() or not np.isfinite(scores_b).all():
        raise PairedComparisonError("non-finite y_score")
    if len(set(y.tolist())) < 2:
        raise PairedComparisonError("paired delta requires both classes present in y_true (original data)")
    for m in metrics:
        if m not in METRICS:
            raise ValueError(f"unsupported metric={m!r}")
    n_seeds = scores_a.shape[0]
    uniq, pidx = np.unique(np.asarray(patients).astype(str), return_inverse=True)
    P = len(uniq)

    # original-data point estimates, per seed
    ones = np.ones((1, n))
    orig_a = [weighted_metrics(y, scores_a[s], ones, metrics) for s in range(n_seeds)]
    orig_b = [weighted_metrics(y, scores_b[s], ones, metrics) for s in range(n_seeds)]

    rng = np.random.default_rng(seed)
    reps: dict[str, list[np.ndarray]] = {m: [] for m in metrics}
    for lo in range(0, n_bootstrap, chunk):
        B = min(chunk, n_bootstrap - lo)
        W = draw_patient_weights(P, B, rng)[:, pidx]      # ONE draw, shared by all seeds and both reps
        acc = {m: np.zeros(B) for m in metrics}
        for s in range(n_seeds):
            ma = weighted_metrics(y, scores_a[s], W, metrics)
            mb = weighted_metrics(y, scores_b[s], W, metrics)
            for m in metrics:
                acc[m] += mb[m] - ma[m]
        for m in metrics:
            reps[m].append(acc[m] / n_seeds)

    results: dict[str, RepeatedCvDeltaResult] = {}
    for m in metrics:
        all_d = np.concatenate(reps[m]) if reps[m] else np.empty(0)
        d = all_d[np.isfinite(all_d)]
        ci = np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan)
        va = np.array([o[m][0] for o in orig_a])
        vb = np.array([o[m][0] for o in orig_b])
        results[m] = RepeatedCvDeltaResult(
            metric=m, mean_a=float(va.mean()), mean_b=float(vb.mean()), delta_mean=float((vb - va).mean()),
            sd_delta_across_seeds=float((vb - va).std(ddof=1)) if n_seeds > 1 else float("nan"),
            ci_low=float(ci[0]), ci_high=float(ci[1]), n_seeds=n_seeds, n_bootstrap=n_bootstrap,
            n_valid=len(d), n_skipped=int(len(all_d) - len(d)),
            replicate_deltas=d if return_replicates else None,
        )
    return results
