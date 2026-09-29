"""TCGA patient-level survival evaluation library (Full vs EAF, paired).

Pure numpy/scipy/sklearn -- neither scikit-survival nor lifelines is
installed in ``eaf_env`` (and no dependency may be added), so every survival
metric here is implemented from scratch and verified in
``tests/wsi_pipeline/test_tcga_survival.py`` against brute-force reference
loops and ``statsmodels.PHReg``.

Protocol (frozen, documented in docs/pipeline.md):

* One row per PATIENT. Multiple slides of a patient are aggregated by the
  arithmetic MEAN of their slide embeddings (``aggregate_patient_embeddings``).
* Patient-disjoint k-fold CV, stratified on the event indicator. The fold
  assignment depends only on (patient ids, events, seed) and is therefore
  identical for every representation (Full vs EAF are paired by construction).
* Head: L2-regularised Cox (Breslow ties), train-only standardisation, alpha
  chosen by an inner patient-disjoint CV on the TRAINING fold only (never on
  the test fold) unless a fixed alpha is passed.
* Metrics: Harrell C, Uno C (IPCW, truncated at ``tau``), integrated Brier
  score (IPCW, Graf), all per fold, plus a pooled out-of-fold C-index computed
  on within-fold rank-normalised risks (raw linear predictors of different
  fold models are not on a common scale).
* Paired delta EAF - Full: patient bootstrap (one row per patient => the
  patient IS the cluster) over the pooled out-of-fold predictions.

Metric conventions (``convention`` argument, default ``"sksurv"``): the
default follows scikit-survival 0.25 exactly in the presence of tied times
(frequent for TCGA follow-up in days):

* C1: a pair (i, j) is comparable iff ``event_i == 1`` and (``time_i < time_j``
  or (``time_i == time_j`` and ``event_j == 0``)); two events at the same time
  are not comparable;
* C2: the Kaplan-Meier estimate of the censoring survival G divides by
  ``n(t) - d(t)`` (risk set minus the events at t, which precede censorings);
* C5: risks within 1e-8 are tied (0.5 credit).

``convention="legacy"`` reproduces the pre-2026-09 behaviour (``time_i < time_j``
only, risk set n(t), exact risk equality) and exists only for back-compat tests.
The tau truncation (``effective_tau``: last time with G >= g_floor) and the
tau quantile are PROTOCOL choices, not sksurv behaviour (a documented
deviation). Rows with missing / non-positive time or a
non-binary event are DROPPED and counted (``clean_survival_table``), never
imputed.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from src.wsi_pipeline.paired_comparison import DeltaMetricResult, PairedSurvivalPrediction

# --------------------------------------------------------------------------
# Frozen thresholds (also written to run.json)
# --------------------------------------------------------------------------
MIN_EVENTS_DEFAULT = 20            # cohort/endpoint skipped if fewer events in total
MIN_USABLE_FOLDS_DEFAULT = 2       # ... or fewer usable folds
MIN_TRAIN_EVENTS_FOLD = 10         # a fold is usable iff train events >= 10 ...
MIN_TEST_EVENTS_FOLD = 3           # ... and test events >= 3
G_FLOOR = 0.05                     # IPCW: drop pairs/times where censoring survival G < 0.05
TAU_QUANTILE_DEFAULT = 0.75        # tau = 75th percentile of observed follow-up (per cohort/endpoint)
ALPHA_GRID_DEFAULT = (1e-2, 1e-1, 1.0, 10.0, 100.0)
ALPHA_FALLBACK = 1.0               # used only if inner CV has no valid fold
ENDPOINTS = ("OS", "PFI")
CONVENTIONS = ("sksurv", "legacy")
DEFAULT_CONVENTION = "sksurv"
TIED_RISK_TOL = 1e-8               # sksurv `tied_tol`; used only with convention="sksurv"
# Documented, deterministic deviations from scikit-survival behaviour (protocol, not implementation):
DOCUMENTED_DEVIATIONS = (
    "tau = tau_quantile of TRAIN follow-up, then truncated to the last train time with censoring survival G_train >= g_floor (0.05); "
    "sksurv takes tau as given",
    "IBS time grid and its truncation are derived from the TRAIN fold only",
)


def _check_convention(convention: str) -> str:
    if convention not in CONVENTIONS:
        raise ValueError(f"convention must be one of {CONVENTIONS}, got {convention!r}")
    return convention

SKIP_CLINICAL_MISSING = "clinical_data_missing"
SKIP_ENDPOINT_COLUMNS_MISSING = "endpoint_columns_missing"
SKIP_NO_VALID_LABELS = "no_patients_with_valid_labels"
SKIP_EMBEDDINGS_MISSING = "embeddings_missing"
SKIP_NO_COMMON_PATIENTS = "no_common_patients"
SKIP_INSUFFICIENT_EVENTS = "insufficient_events"
SKIP_INSUFFICIENT_FOLDS = "insufficient_usable_folds"


# --------------------------------------------------------------------------
# Clinical table handling
# --------------------------------------------------------------------------
_PATIENT_COLUMNS = ("patient_id", "bcr_patient_barcode", "case_id", "submitter_id")


def tcga_patient_id(slide_id: str) -> str:
    """TCGA barcode -> patient id (``TCGA-XX-XXXX``)."""
    parts = str(slide_id).split("-")
    return "-".join(parts[:3]) if len(parts) >= 3 and parts[0] == "TCGA" else str(slide_id)


def is_tumour_slide(slide_id: str) -> bool:
    """TCGA sample-type code 01..09 (tumour). Normal tissue (10+) is excluded."""
    parts = str(slide_id).split("-")
    if len(parts) < 4:
        return True  # non-barcode id: cannot tell, do not silently drop
    code = parts[3][:2]
    return code.isdigit() and 1 <= int(code) <= 9


def _endpoint_columns(fieldnames: Sequence[str], endpoint: str) -> tuple[str | None, str | None]:
    names = set(fieldnames)
    time_col = next((c for c in (f"{endpoint}_time", f"{endpoint}.time", f"{endpoint}_days") if c in names), None)
    event_col = next((c for c in (f"{endpoint}_event", endpoint) if c in names), None)
    return time_col, event_col


def read_clinical_table(path: Path, *, cohort: str | None = None) -> tuple[list[dict], list[str]]:
    """Read a CSV/TSV clinical file. If the file has a ``type`` column (TCGA-CDR,
    values like ``BRCA``) and ``cohort`` is given (``TCGA-BRCA``), only that
    cohort's rows are kept. Returns (rows, fieldnames)."""
    delimiter = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    if cohort and "type" in fieldnames:
        short = cohort.removeprefix("TCGA-")
        rows = [r for r in rows if (r.get("type") or "").strip() in (short, cohort)]
    return rows, fieldnames


@dataclass(frozen=True)
class CleanResult:
    patient_ids: list[str]
    time: np.ndarray
    event: np.ndarray
    dropped: dict[str, int]


def _to_float(value) -> float:
    try:
        text = str(value).strip()
        if text == "" or text.lower() in ("na", "nan", "none", "[not available]", "[not applicable]", "[discrepancy]", "#n/a"):
            return float("nan")
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def clean_survival_table(
    patient_ids: Sequence[str], time: Sequence, event: Sequence
) -> CleanResult:
    """Drop (and count) rows with missing patient id, missing/non-finite time,
    non-positive time, missing event, non-binary event, or conflicting
    duplicates for the same patient. Identical duplicates are collapsed."""
    dropped = {"missing_patient_id": 0, "missing_time": 0, "nonpositive_time": 0, "missing_or_invalid_event": 0, "duplicate_conflict": 0, "duplicate_identical": 0}
    seen: dict[str, tuple[float, int]] = {}
    conflicts: set[str] = set()
    order: list[str] = []
    for pid, t, e in zip(patient_ids, time, event):
        pid = (pid or "").strip() if isinstance(pid, str) else ""
        if not pid:
            dropped["missing_patient_id"] += 1
            continue
        tf = _to_float(t)
        if not np.isfinite(tf):
            dropped["missing_time"] += 1
            continue
        if tf <= 0:
            dropped["nonpositive_time"] += 1
            continue
        ef = _to_float(e)
        if not np.isfinite(ef) or ef not in (0.0, 1.0):
            dropped["missing_or_invalid_event"] += 1
            continue
        rec = (tf, int(ef))
        if pid in seen:
            if seen[pid] == rec:
                dropped["duplicate_identical"] += 1
            else:
                conflicts.add(pid)
            continue
        seen[pid] = rec
        order.append(pid)
    kept = [p for p in order if p not in conflicts]
    dropped["duplicate_conflict"] = len(conflicts)
    return CleanResult(
        patient_ids=kept,
        time=np.array([seen[p][0] for p in kept], dtype=float),
        event=np.array([seen[p][1] for p in kept], dtype=int),
        dropped=dropped,
    )


def load_endpoint_from_rows(rows: list[dict], fieldnames: Sequence[str], endpoint: str) -> tuple[CleanResult | None, str | None]:
    """Return (CleanResult, None) or (None, skip_reason)."""
    time_col, event_col = _endpoint_columns(fieldnames, endpoint)
    id_col = next((c for c in _PATIENT_COLUMNS if c in fieldnames), None)
    if time_col is None or event_col is None or id_col is None:
        return None, SKIP_ENDPOINT_COLUMNS_MISSING
    clean = clean_survival_table([r.get(id_col, "") for r in rows], [r.get(time_col) for r in rows], [r.get(event_col) for r in rows])
    if len(clean.patient_ids) == 0:
        return None, SKIP_NO_VALID_LABELS
    return clean, None


# --------------------------------------------------------------------------
# Embeddings
# --------------------------------------------------------------------------
def aggregate_patient_embeddings(slide_ids: Sequence[str], embeddings: np.ndarray) -> tuple[list[str], np.ndarray, dict[str, int]]:
    """Mean of all slide embeddings of the same patient (order of first
    appearance). Returns (patient_ids, X[n_patients, d], n_slides_per_patient)."""
    groups: dict[str, list[int]] = {}
    for i, sid in enumerate(slide_ids):
        groups.setdefault(tcga_patient_id(sid), []).append(i)
    pids = list(groups)
    X = np.stack([np.mean(embeddings[groups[p]], axis=0) for p in pids]) if pids else np.empty((0, embeddings.shape[1] if embeddings.ndim == 2 else 0))
    return pids, X, {p: len(groups[p]) for p in pids}


# --------------------------------------------------------------------------
# Concordance metrics
# --------------------------------------------------------------------------
def _validate(time, event, risk=None):
    time = np.asarray(time, dtype=float)
    event = np.asarray(event).astype(bool)
    if time.shape != event.shape or time.ndim != 1:
        raise ValueError("time and event must be 1D and the same length")
    if not np.all(np.isfinite(time)):
        raise ValueError("non-finite time")
    if risk is not None:
        risk = np.asarray(risk, dtype=float)
        if risk.shape != time.shape or not np.all(np.isfinite(risk)):
            raise ValueError("risk must be finite and match time")
    return time, event, risk


def _later(time: np.ndarray, event: np.ndarray, convention: str = DEFAULT_CONVENTION) -> np.ndarray:
    """L[i, j] = 1 iff j counts as 'later than i' for an event anchor i.
    sksurv: time_i < time_j, or time_i == time_j with j censored (C1). legacy: time_i < time_j."""
    lt = time[:, None] < time[None, :]
    if _check_convention(convention) == "legacy":
        return lt
    return lt | ((time[:, None] == time[None, :]) & ~np.asarray(event).astype(bool)[None, :])


def _comparable(time: np.ndarray, event: np.ndarray, convention: str = DEFAULT_CONVENTION) -> np.ndarray:
    """B[i, j] = 1 iff event_i and j is later than i (see ``_later``)."""
    event = np.asarray(event).astype(bool)
    return event[:, None] & _later(time, event, convention)


def _concordance_matrix(risk: np.ndarray, convention: str = DEFAULT_CONVENTION) -> np.ndarray:
    """C[i, j] = 1 if risk_i > risk_j, 0.5 if tied, else 0 (higher risk = earlier event).
    sksurv: tied iff |risk_i - risk_j| <= 1e-8 (C5); legacy: exact equality."""
    if _check_convention(convention) == "legacy":
        return (risk[:, None] > risk[None, :]).astype(float) + 0.5 * (risk[:, None] == risk[None, :])
    d = risk[:, None] - risk[None, :]
    tied = np.abs(d) <= TIED_RISK_TOL
    return ((d > 0) & ~tied).astype(float) + 0.5 * tied


def harrell_cindex(time, event, risk, convention: str = DEFAULT_CONVENTION) -> tuple[float, float]:
    """(C, number_of_comparable_pairs). C is NaN when there are no comparable pairs."""
    time, event, risk = _validate(time, event, risk)
    W = _comparable(time, event, convention).astype(float)
    denom = W.sum()
    if denom == 0:
        return float("nan"), 0.0
    return float((W * _concordance_matrix(risk, convention)).sum() / denom), float(denom)


def km_censoring_distribution(time, event, convention: str = DEFAULT_CONVENTION) -> tuple[np.ndarray, np.ndarray]:
    """Kaplan-Meier estimate of the CENSORING survival G(t) = P(C > t):
    the roles of event/censoring are swapped, events at t precede censoring at t.
    sksurv (C2): risk set n(t) - d(t) (events at t removed); legacy: n(t).
    Returns (unique_times, G at those times); G is right-continuous, 1 before the first time."""
    time, event, _ = _validate(time, event)
    sk = _check_convention(convention) == "sksurv"
    censored = ~event
    uniq = np.unique(time)
    G = np.empty(len(uniq))
    g = 1.0
    for k, t in enumerate(uniq):
        at_risk = np.count_nonzero(time >= t)
        if sk:
            at_risk -= np.count_nonzero((time == t) & event)
        c = np.count_nonzero((time == t) & censored)
        if at_risk > 0:
            g *= 1.0 - c / at_risk
        G[k] = g
    return uniq, G


def eval_censoring_G(km: tuple[np.ndarray, np.ndarray], t) -> np.ndarray:
    times, G = km
    t = np.asarray(t, dtype=float)
    idx = np.searchsorted(times, t, side="right") - 1
    return np.where(idx >= 0, G[np.clip(idx, 0, None)], 1.0)


def default_tau(time: Sequence[float], quantile: float = TAU_QUANTILE_DEFAULT) -> float:
    """Evaluation horizon: ``quantile`` of ALL observed follow-up times of the
    cohort/endpoint (label-only; identical for every representation and fold)."""
    return float(np.quantile(np.asarray(time, dtype=float), quantile))


def effective_tau(train_km: tuple[np.ndarray, np.ndarray], tau: float, g_floor: float = G_FLOOR) -> float:
    """Truncate tau to the last time at which the censoring survival is >= g_floor,
    so no pair carries an IPCW weight larger than 1/g_floor^2."""
    times, G = train_km
    ok = times[G >= g_floor]
    cap = float(ok.max()) if len(ok) else 0.0
    return min(float(tau), cap)


def _uno_weights(time, event, km, tau, g_floor=G_FLOOR):
    # anchor weights (convention independent given km)
    G = eval_censoring_G(km, time)
    w_i = np.where(event & (time < tau) & (G >= g_floor), 1.0 / np.maximum(G, 1e-12) ** 2, 0.0)
    return w_i


def uno_cindex(train_time, train_event, time, event, risk, tau: float, g_floor: float = G_FLOOR,
               convention: str = DEFAULT_CONVENTION) -> tuple[float, float, float]:
    """Uno's IPCW C-index on (time, event, risk), with the censoring
    distribution estimated on the TRAINING data and truncation at
    ``min(tau, last train time with G >= g_floor)``.
    Returns (C, weighted_denominator, tau_effective); C is NaN if no usable pair."""
    time, event, risk = _validate(time, event, risk)
    train_time, train_event, _ = _validate(train_time, train_event)
    km = km_censoring_distribution(train_time, train_event, convention)
    tau_eff = effective_tau(km, tau, g_floor)
    w_i = _uno_weights(time, event, km, tau_eff, g_floor)
    W = w_i[:, None] * _later(time, event, convention)
    denom = W.sum()
    if denom == 0:
        return float("nan"), 0.0, tau_eff
    return float((W * _concordance_matrix(risk, convention)).sum() / denom), float(denom), tau_eff


# --------------------------------------------------------------------------
# Brier score / IBS
# --------------------------------------------------------------------------
def brier_scores(train_time, train_event, time, event, surv: np.ndarray, eval_times: np.ndarray, g_floor: float = G_FLOOR,
                 convention: str = DEFAULT_CONVENTION) -> np.ndarray:
    """IPCW (Graf) Brier score at each of ``eval_times``.
    surv[i, k] = predicted P(T_i > eval_times[k]). Censoring distribution from TRAIN."""
    time, event, _ = _validate(time, event)
    km = km_censoring_distribution(*_validate(train_time, train_event)[:2], convention=convention)
    eval_times = np.asarray(eval_times, dtype=float)
    out = np.empty(len(eval_times))
    G_i = np.maximum(eval_censoring_G(km, time), 1e-12)
    for k, t in enumerate(eval_times):
        G_t = max(float(eval_censoring_G(km, t)), 1e-12)
        died = event & (time <= t)
        alive = time > t
        term = np.zeros(len(time))
        term[died] = surv[died, k] ** 2 / G_i[died]
        term[alive] = (1.0 - surv[alive, k]) ** 2 / G_t
        out[k] = term.mean()
    return out


def integrated_brier_score(bs: np.ndarray, eval_times: np.ndarray) -> float:
    eval_times = np.asarray(eval_times, dtype=float)
    return float(np.trapezoid(bs, eval_times) / (eval_times[-1] - eval_times[0]))


def ibs_time_grid(test_time, test_event, train_km, tau: float, n_points: int = 20, g_floor: float = G_FLOOR, min_events_in_window: int = 5):
    """Grid from the 10th percentile of test EVENT times to tau_eff. Returns
    (grid, None) or (None, reason)."""
    test_time = np.asarray(test_time, dtype=float)
    test_event = np.asarray(test_event).astype(bool)
    if test_event.sum() < min_events_in_window:
        return None, f"fewer than {min_events_in_window} test events"
    tau_eff = effective_tau(train_km, tau, g_floor)
    lo = float(np.quantile(test_time[test_event], 0.10))
    if not tau_eff > lo:
        return None, "censoring distribution degenerate before the first test events (tau_eff <= t_lo)"
    grid = np.linspace(lo, tau_eff, n_points)
    n_window = int(np.count_nonzero(test_event & (test_time >= lo) & (test_time <= tau_eff)))
    if n_window < min_events_in_window:
        return None, f"fewer than {min_events_in_window} test events inside [t_lo, tau_eff]"
    return grid, None


# --------------------------------------------------------------------------
# Regularised Cox model (Breslow ties)
# --------------------------------------------------------------------------
def cox_neg_loglik_and_grad(w: np.ndarray, X: np.ndarray, time: np.ndarray, event: np.ndarray, *, alpha: float = 0.0):
    """Penalised mean negative Breslow partial log-likelihood
    ``-(1/n) sum_events [lp_i - log sum_{j: t_j >= t_i} exp(lp_j)] + alpha/2 ||w||^2``
    and its gradient. Data need not be sorted."""
    order = np.argsort(time, kind="mergesort")
    Xs, ts, es = X[order], time[order], event[order].astype(bool)
    n = len(ts)
    lp = Xs @ w
    m = lp.max()
    e = np.exp(lp - m)
    S0 = np.cumsum(e[::-1])[::-1]                       # suffix sums (risk set if no ties)
    first = np.searchsorted(ts, ts, side="left")         # first index of each tied group
    S0i = S0[first]
    ll = np.sum((lp - m - np.log(S0i))[es])
    S1 = np.cumsum((e[:, None] * Xs)[::-1], axis=0)[::-1]
    S1i = S1[first]
    grad_ll = np.sum(Xs[es] - S1i[es] / S0i[es, None], axis=0)
    loss = -ll / n + 0.5 * alpha * float(w @ w)
    grad = -grad_ll / n + alpha * w
    return float(loss), grad


class CoxRidge:
    """L2-penalised Cox proportional-hazards head on standardised embeddings."""

    def __init__(self, alpha: float = 1.0, max_iter: int = 300):
        self.alpha = alpha
        self.max_iter = max_iter

    def fit(self, X, time, event, *, standardize: bool = True):
        from scipy.optimize import minimize

        X = np.asarray(X, dtype=float)
        time = np.asarray(time, dtype=float)
        event = np.asarray(event).astype(int)
        self.mean_ = X.mean(0) if standardize else np.zeros(X.shape[1])
        std = X.std(0) if standardize else np.ones(X.shape[1])
        self.scale_ = np.where(std > 1e-8, std, 1.0)
        Z = (X - self.mean_) / self.scale_
        res = minimize(
            lambda w: cox_neg_loglik_and_grad(w, Z, time, event, alpha=self.alpha),
            np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter},
        )
        self.coef_ = res.x
        self.converged_ = bool(res.success)
        # Breslow baseline cumulative hazard (with shift m for stability)
        lp = Z @ self.coef_
        self._shift = float(lp.max())
        e = np.exp(lp - self._shift)
        order = np.argsort(time, kind="mergesort")
        ts, es, ee = time[order], event[order].astype(bool), e[order]
        S0 = np.cumsum(ee[::-1])[::-1]
        first = np.searchsorted(ts, ts, side="left")
        ev_times = np.unique(ts[es])
        d = np.array([np.count_nonzero(es & (ts == t)) for t in ev_times], dtype=float)
        s0 = np.array([S0[np.searchsorted(ts, t, side="left")] for t in ev_times])
        self.baseline_times_ = ev_times
        self.baseline_cumhaz_ = np.cumsum(d / s0)
        del first
        return self

    def predict_risk(self, X) -> np.ndarray:
        return ((np.asarray(X, dtype=float) - self.mean_) / self.scale_) @ self.coef_

    def predict_survival(self, X, times) -> np.ndarray:
        lp = self.predict_risk(X) - self._shift
        idx = np.searchsorted(self.baseline_times_, np.asarray(times, dtype=float), side="right") - 1
        H0 = np.where(idx >= 0, self.baseline_cumhaz_[np.clip(idx, 0, None)], 0.0)
        return np.exp(-np.exp(lp)[:, None] * H0[None, :])


def select_alpha_inner_cv(X, time, event, alpha_grid: Sequence[float], *, seed: int, n_splits: int = 3) -> tuple[float, dict]:
    """Choose alpha by mean Harrell C over an inner patient-disjoint stratified CV
    of the TRAINING fold. Ties -> larger alpha. Returns (alpha, {alpha: mean_C})."""
    from sklearn.model_selection import StratifiedKFold

    event = np.asarray(event).astype(int)
    if event.sum() < n_splits * 2:
        return ALPHA_FALLBACK, {}
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores: dict[float, list[float]] = {a: [] for a in alpha_grid}
    for tr, va in skf.split(X, event):
        if event[tr].sum() < 2 or event[va].sum() < 1:
            continue
        for a in alpha_grid:
            model = CoxRidge(alpha=a).fit(X[tr], time[tr], event[tr])
            c, _ = harrell_cindex(time[va], event[va], model.predict_risk(X[va]))
            if np.isfinite(c):
                scores[a].append(c)
    mean = {a: float(np.mean(v)) for a, v in scores.items() if v}
    if not mean:
        return ALPHA_FALLBACK, {}
    best = max(mean.values())
    return float(max(a for a, s in mean.items() if s >= best - 1e-12)), mean


# --------------------------------------------------------------------------
# Patient-disjoint folds
# --------------------------------------------------------------------------
def make_patient_folds(patient_ids: Sequence[str], event: Sequence[int], *, n_folds: int, seed: int) -> np.ndarray:
    """Fold index per patient (stratified on event, shuffled). Asserts the
    patient-disjointness invariant (ids must be unique)."""
    from sklearn.model_selection import StratifiedKFold

    if len(set(patient_ids)) != len(patient_ids):
        raise ValueError("patient ids must be unique (one row per patient)")
    event = np.asarray(event).astype(int)
    folds = np.full(len(patient_ids), -1, dtype=int)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, te) in enumerate(skf.split(np.zeros(len(event)), event)):
        folds[te] = k
    assert (folds >= 0).all()
    return folds


def fold_usable(event: np.ndarray, folds: np.ndarray, k: int) -> bool:
    te = folds == k
    return int(event[~te].sum()) >= MIN_TRAIN_EVENTS_FOLD and int(event[te].sum()) >= MIN_TEST_EVENTS_FOLD


# --------------------------------------------------------------------------
# Paired bootstrap of the C-index delta (numpy; lifelines-free)
# --------------------------------------------------------------------------
def _bootstrap_quadratic(A: np.ndarray, W: np.ndarray, M: np.ndarray) -> np.ndarray:
    num = ((M @ A) * M).sum(1)
    den = ((M @ W) * M).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def paired_delta_cindex_numpy(
    predictions: list[PairedSurvivalPrediction], *, kind: str = "harrell", n_bootstrap: int = 1000, seed: int = 42,
    tau: float | None = None, censoring_km: tuple[np.ndarray, np.ndarray] | None = None, convention: str = DEFAULT_CONVENTION,
) -> tuple[DeltaMetricResult, dict]:
    """delta = C(B) - C(A) (B = EAF, A = Full) with a patient bootstrap. One
    ``PairedSurvivalPrediction`` per patient, hence resampling patients IS the
    patient-clustered bootstrap. Drop-in numpy replacement of
    ``paired_comparison.paired_delta_cindex`` (which needs lifelines, absent
    from eaf_env). ``kind='uno'`` needs ``tau`` and (optionally) a fixed
    censoring KM (default: KM of the evaluated cohort); weights are then held
    fixed across bootstrap replicates. Returns (DeltaMetricResult, extras)
    where extras holds ``p_value`` (two-sided bootstrap) and ``n_pairs``."""
    if kind not in ("harrell", "uno"):
        raise ValueError(kind)
    time = np.array([p.time for p in predictions], dtype=float)
    event = np.array([p.event for p in predictions]).astype(bool)
    ra = np.array([p.risk_score_a for p in predictions], dtype=float)
    rb = np.array([p.risk_score_b for p in predictions], dtype=float)
    n = len(time)
    if kind == "harrell":
        W = _comparable(time, event, convention).astype(float)
        metric = "harrell_cindex"
    else:
        if tau is None:
            raise ValueError("uno requires tau")
        km = censoring_km or km_censoring_distribution(time, event, convention)
        tau_eff = effective_tau(km, tau)
        W = _uno_weights(time, event, km, tau_eff)[:, None] * _later(time, event, convention)
        metric = "uno_cindex"
    if W.sum() == 0:
        raise ValueError("no comparable pairs")
    Aa, Ab = W * _concordance_matrix(ra, convention), W * _concordance_matrix(rb, convention)
    value_a, value_b = float(Aa.sum() / W.sum()), float(Ab.sum() / W.sum())
    rng = np.random.default_rng(seed)
    deltas = []
    chunk = 100
    for start in range(0, n_bootstrap, chunk):
        b = min(chunk, n_bootstrap - start)
        idx = rng.integers(0, n, size=(b, n))
        M = np.zeros((b, n))
        for r in range(b):
            M[r] = np.bincount(idx[r], minlength=n)
        deltas.append(_bootstrap_quadratic(Ab, W, M) - _bootstrap_quadratic(Aa, W, M))
    d = np.concatenate(deltas) if deltas else np.array([])
    d = d[np.isfinite(d)]
    ci = np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan)
    delta = value_b - value_a
    p = float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))) if len(d) else float("nan")
    result = DeltaMetricResult(metric=metric, value_a=value_a, value_b=value_b, delta=delta, ci_low=float(ci[0]), ci_high=float(ci[1]), n_bootstrap=len(d))
    return result, {"p_value": p, "n_pairs": float(W.sum())}


# --------------------------------------------------------------------------
# Orchestration for one cohort/endpoint
# --------------------------------------------------------------------------
@dataclass
class EndpointResult:
    predictions: list[dict] = field(default_factory=list)
    metrics: list[dict] = field(default_factory=list)
    deltas: list[dict] = field(default_factory=list)
    skipped: list[dict] = field(default_factory=list)


def _skip(cohort, endpoint, reason, detail="", representation="", scope="cohort_endpoint") -> dict:
    return {"cohort": cohort, "endpoint": endpoint, "representation": representation, "scope": scope, "reason": reason, "detail": detail}


def precheck_endpoint(event: np.ndarray, folds: np.ndarray, n_folds: int, *, min_events: int, min_usable_folds: int) -> tuple[str | None, str]:
    """Returns (skip_reason, detail)."""
    n_events = int(np.sum(event))
    if n_events < min_events:
        return SKIP_INSUFFICIENT_EVENTS, f"{n_events} events < min_events={min_events}"
    usable = sum(fold_usable(event, folds, k) for k in range(n_folds))
    if usable < min_usable_folds:
        return SKIP_INSUFFICIENT_FOLDS, f"{usable} usable folds < {min_usable_folds} (fold usable iff train events >= {MIN_TRAIN_EVENTS_FOLD} and test events >= {MIN_TEST_EVENTS_FOLD})"
    return None, ""


def evaluate_endpoint(
    cohort: str,
    endpoint: str,
    patient_ids: Sequence[str],
    time: np.ndarray,
    event: np.ndarray,
    features: Mapping[str, np.ndarray],
    *,
    baseline: str = "full",
    n_slides: Mapping[str, int] | None = None,
    n_folds: int = 5,
    seed: int = 42,
    n_bootstrap: int = 1000,
    min_events: int = MIN_EVENTS_DEFAULT,
    min_usable_folds: int = MIN_USABLE_FOLDS_DEFAULT,
    alpha: float | None = None,
    alpha_grid: Sequence[float] = ALPHA_GRID_DEFAULT,
    tau: float | None = None,
    tau_quantile: float = TAU_QUANTILE_DEFAULT,
) -> EndpointResult:
    """``features[rep]`` is an (n_patients, d) array ALIGNED with ``patient_ids``
    (the caller guarantees every representation covers the same patients)."""
    out = EndpointResult()
    time = np.asarray(time, dtype=float)
    event = np.asarray(event).astype(int)
    n = len(patient_ids)
    for rep, X in features.items():
        if np.asarray(X).shape[0] != n:
            raise ValueError(f"features[{rep!r}] not aligned with patient_ids")
    folds = make_patient_folds(patient_ids, event, n_folds=n_folds, seed=seed)
    reason, detail = precheck_endpoint(event, folds, n_folds, min_events=min_events, min_usable_folds=min_usable_folds)
    if reason:
        out.skipped.append(_skip(cohort, endpoint, reason, detail))
        return out
    tau = default_tau(time, tau_quantile) if tau is None else float(tau)
    usable = [k for k in range(n_folds) if fold_usable(event, folds, k)]
    oof_rank: dict[str, np.ndarray] = {r: np.full(n, np.nan) for r in features}
    fold_scores: dict[str, dict[str, list[float]]] = {r: {"harrell_cindex": [], "uno_cindex": []} for r in features}

    def metric_row(rep, scope, fold, name, value, n_pat, n_ev, status="ok", reason="", tau_used=np.nan):
        out.metrics.append({"cohort": cohort, "endpoint": endpoint, "representation": rep, "scope": scope, "fold": fold, "metric": name,
                            "value": value, "n_patients": n_pat, "n_events": n_ev, "tau": tau_used, "status": status, "reason": reason})

    for rep, X in features.items():
        X = np.asarray(X, dtype=float)
        for k in usable:
            te = folds == k
            tr = ~te
            a, alpha_scores = (float(alpha), {}) if alpha is not None else select_alpha_inner_cv(X[tr], time[tr], event[tr], alpha_grid, seed=seed + k)
            model = CoxRidge(alpha=a).fit(X[tr], time[tr], event[tr])
            risk = model.predict_risk(X[te])
            ranks = (np.argsort(np.argsort(risk, kind="mergesort"), kind="mergesort") / max(te.sum() - 1, 1)).astype(float)
            oof_rank[rep][te] = ranks
            n_te, ev_te = int(te.sum()), int(event[te].sum())
            for i, pid in enumerate(np.asarray(patient_ids)[te]):
                out.predictions.append({
                    "cohort": cohort, "endpoint": endpoint, "representation": rep, "fold": k, "patient_id": pid,
                    "time": float(time[te][i]), "event": int(event[te][i]), "n_slides": (n_slides or {}).get(pid, ""),
                    "risk": float(risk[i]), "risk_rank_in_fold": float(ranks[i]), "alpha": a, "cox_converged": model.converged_,
                })
            c_h, _ = harrell_cindex(time[te], event[te], risk)
            c_u, _, tau_eff = uno_cindex(time[tr], event[tr], time[te], event[te], risk, tau)
            metric_row(rep, "fold", k, "harrell_cindex", c_h, n_te, ev_te, *(("ok", "") if np.isfinite(c_h) else ("skipped", "no comparable pairs")))
            metric_row(rep, "fold", k, "uno_cindex", c_u, n_te, ev_te, *(("ok", "") if np.isfinite(c_u) else ("skipped", "no usable IPCW pairs")), tau_used=tau_eff)
            if np.isfinite(c_h):
                fold_scores[rep]["harrell_cindex"].append(c_h)
            if np.isfinite(c_u):
                fold_scores[rep]["uno_cindex"].append(c_u)
            # IBS
            km = km_censoring_distribution(time[tr], event[tr].astype(bool))
            grid, why = ibs_time_grid(time[te], event[te], km, tau)
            if grid is None:
                metric_row(rep, "fold", k, "ibs", float("nan"), n_te, ev_te, "skipped", why)
                out.skipped.append(_skip(cohort, endpoint, "ibs_not_computable", f"fold {k}: {why}", rep, "metric"))
            else:
                surv = model.predict_survival(X[te], grid)
                ibs = integrated_brier_score(brier_scores(time[tr], event[tr].astype(bool), time[te], event[te].astype(bool), surv, grid), grid)
                metric_row(rep, "fold", k, "ibs", ibs, n_te, ev_te, tau_used=float(grid[-1]))
        for name, vals in fold_scores[rep].items():
            if vals:
                metric_row(rep, "fold_mean", "", name, float(np.mean(vals)), int(sum(~np.isnan(oof_rank[rep]))), int(event[~np.isnan(oof_rank[rep])].sum()))
                metric_row(rep, "fold_std", "", name, float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan"), 0, 0)

    # pooled out-of-fold (patients of usable folds only; identical set for every rep)
    covered = ~np.isnan(oof_rank[next(iter(features))])
    n_cov, ev_cov = int(covered.sum()), int(event[covered].sum())
    km_pool = km_censoring_distribution(time[covered], event[covered].astype(bool))
    tau_pool = effective_tau(km_pool, tau)
    for rep in features:
        c_h, _ = harrell_cindex(time[covered], event[covered], oof_rank[rep][covered])
        c_u = _pooled_uno(time[covered], event[covered], oof_rank[rep][covered], km_pool, tau_pool)
        metric_row(rep, "pooled_oof", "", "harrell_cindex", c_h, n_cov, ev_cov)
        metric_row(rep, "pooled_oof", "", "uno_cindex", c_u, n_cov, ev_cov, tau_used=tau_pool)

    if baseline not in features:
        out.skipped.append(_skip(cohort, endpoint, SKIP_EMBEDDINGS_MISSING, f"baseline representation {baseline!r} unavailable; no paired delta"))
        return out
    for rep in features:
        if rep == baseline:
            continue
        preds = [
            PairedSurvivalPrediction(patient_id=str(patient_ids[i]), event=int(event[i]), time=float(time[i]),
                                     risk_score_a=float(oof_rank[baseline][i]), risk_score_b=float(oof_rank[rep][i]))
            for i in np.flatnonzero(covered)
        ]
        for kind in ("harrell", "uno"):
            res, extra = paired_delta_cindex_numpy(preds, kind=kind, n_bootstrap=n_bootstrap, seed=seed, tau=tau, censoring_km=km_pool if kind == "uno" else None)
            out.deltas.append({
                "cohort": cohort, "endpoint": endpoint, "baseline": baseline, "representation": rep, "metric": f"{res.metric}_pooled_oof",
                "value_baseline": res.value_a, "value_representation": res.value_b, "delta_eaf_minus_full": res.delta,
                "ci_low": res.ci_low, "ci_high": res.ci_high, "p_value_bootstrap": extra["p_value"], "n_bootstrap": res.n_bootstrap,
                "n_patients": n_cov, "n_events": ev_cov, "n_pairs": extra["n_pairs"], "unit": "patient_bootstrap",
                "tau": tau_pool if kind == "uno" else float("nan"),
            })
        fm_a, fm_b = fold_scores[baseline]["harrell_cindex"], fold_scores[rep]["harrell_cindex"]
        if fm_a and len(fm_a) == len(fm_b):
            out.deltas.append({
                "cohort": cohort, "endpoint": endpoint, "baseline": baseline, "representation": rep, "metric": "harrell_cindex_fold_mean",
                "value_baseline": float(np.mean(fm_a)), "value_representation": float(np.mean(fm_b)),
                "delta_eaf_minus_full": float(np.mean(fm_b) - np.mean(fm_a)), "ci_low": float("nan"), "ci_high": float("nan"),
                "p_value_bootstrap": float("nan"), "n_bootstrap": 0, "n_patients": n_cov, "n_events": ev_cov, "n_pairs": float("nan"),
                "unit": "mean_over_folds_no_ci", "tau": float("nan"),
            })
    return out


def _pooled_uno(time, event, risk, km, tau_eff, convention: str = DEFAULT_CONVENTION) -> float:
    w_i = _uno_weights(time, event.astype(bool), km, tau_eff)
    W = w_i[:, None] * _later(time, event, convention)
    den = W.sum()
    return float((W * _concordance_matrix(risk, convention)).sum() / den) if den > 0 else float("nan")
