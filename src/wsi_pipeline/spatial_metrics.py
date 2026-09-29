"""Pure metrics / statistics for the HEST spatial-biology benchmark (Full vs EAF).

numpy / scipy / sklearn only (no torch). Nothing here touches ``$EAF_WSI_ROOT``.
Delta convention everywhere: ``delta = EAF - Full``.

Reused implementations (not duplicated)
    * ``src.evaluation.spatial.metrics.spatial_edges`` -- neighbourhood graph
    * ``src.evaluation.spatial.metrics.moran``        -- Moran's I on that graph
    * ``src.wsi_pipeline.repeated_cv_bootstrap.draw_patient_weights`` -- patient draws

Documented conventions (frozen, NOT tuned)
------------------------------------------
Neighbourhood
    ``spatial_edges(coords, k=6)``: symmetric, unweighted graph; each spot is linked to
    its k=6 nearest neighbours whose distance is <= 2 x (median nearest-neighbour
    distance of the slide). Coordinates are used as given (array or pixel units; the
    rule is scale-free). Moran's I uses the binary symmetric weights of this graph
    (I = N/W0 * sum_ij w_ij z_i z_j / sum_i z_i^2, W0 = 2 x #edges); the SAME graph is
    used for truth and prediction.

Boundary spots (edge metrics) -- defined from GROUND TRUTH only
    * ``edge_rmse``: side(spot) = truth >= T. T is the train-set-derived threshold
      (``SpatialConfig.train_threshold``); if it is None the slide's own truth median is
      used. A spot is a boundary spot iff it is an endpoint of a graph edge whose two
      endpoints lie on opposite sides. RMSE(pred, truth) restricted to those spots.
    * ``edge_rmse_grad``: gradient(spot) = max over neighbours |truth_i - truth_j|;
      boundary = spots with gradient >= the (1-q) quantile (q = ``boundary_grad_q`` =
      0.20) of the slide's own truth gradients (and > 0).
    Predictions never enter boundary definition. < ``min_boundary_spots`` (5) boundary
    spots -> NaN ``too_few_boundary_spots``.

Hotspots -- defined from GROUND TRUTH only
    * ``hotspot_*_q``: hotspot = truth >= quantile(truth, 1 - q), q = ``hotspot_q`` = 0.20
      (slide's own top 20 %).
    * ``hotspot_*_thr``: hotspot = truth >= T (global train-derived threshold).
    AUROC (tie-aware Mann-Whitney) and AUPRC (average precision, tie-aware) of the
    PREDICTION as a score for hotspot membership. Single-class labels -> NaN
    ``single_class_hotspot``.

Aggregation (PATIENT is the unit)
    PRIMARY: per-slide metric -> patient value = mean over that patient's valid slides
    (slides weighted equally within a patient) -> cohort value = mean over patients
    (each patient weight 1). Spots and slides are never independent observations.
    SECONDARY (``pooled_pearson``, ``pooled_spearman``, ``pooled_rmse``): all spots of
    all resampled patients pooled (large patients weigh more). ``pooled_spearman`` is
    Pearson on ranks computed once over all spots of the full dataset (approximation
    that keeps the bootstrap vectorised). Pooled metrics are pooled over slides, so
    slide-specific offsets contribute -- interpret as secondary.

Bootstrap
    Patients resampled with replacement, ONE shared draw for both representations (and
    all probe seeds); per-replicate delta = mean over seeds of (EAF - Full).
    Percentile 95 % CI. A replicate is invalid for a metric when no patient of the draw
    has a valid value for both representations in every seed.

Direction registry: ``METRIC_DIRECTIONS`` + ``delta_labels``.
Informativeness: ``classify_program_informativeness`` (Full, train-side only by default;
    the rule must not depend on delta-EAF or on test-set Full performance, else the
    weak-signal label would be selected on the outcome).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.evaluation.spatial.metrics import moran, spatial_edges
from src.wsi_pipeline.repeated_cv_bootstrap import draw_patient_weights

HIGHER = "higher_is_better"
LOWER = "lower_is_better"
TARGET_ONE = "closer_to_one"

METRIC_DIRECTIONS: dict[str, str] = {
    "pearson": HIGHER,
    "spearman": HIGHER,
    "rmse": LOWER,
    "edge_rmse": LOWER,
    "edge_rmse_grad": LOWER,
    "moran_abs_error": LOWER,
    "moran_preservation": TARGET_ONE,          # I_pred / I_true, informational
    "moran_preservation_abs_dev": LOWER,       # |I_pred / I_true - 1|, bootstrapped
    "hotspot_auroc_q": HIGHER,
    "hotspot_auprc_q": HIGHER,
    "hotspot_auroc_thr": HIGHER,
    "hotspot_auprc_thr": HIGHER,
    "pooled_pearson": HIGHER,
    "pooled_spearman": HIGHER,
    "pooled_rmse": LOWER,
}
SLIDE_METRICS = ("pearson", "spearman", "rmse", "edge_rmse", "edge_rmse_grad", "moran_abs_error",
                 "moran_preservation", "moran_preservation_abs_dev", "hotspot_auroc_q", "hotspot_auprc_q",
                 "hotspot_auroc_thr", "hotspot_auprc_thr")
POOLED_METRICS = ("pooled_pearson", "pooled_spearman", "pooled_rmse")
# metrics that are bootstrapped (everything except the informational preservation ratio)
BOOTSTRAP_METRICS = tuple(m for m in SLIDE_METRICS if m != "moran_preservation") + POOLED_METRICS
DEFAULT_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)  # frozen, on standardized X


def delta_labels(metric: str, delta: float) -> dict[str, Any]:
    """Label delta = EAF - Full. Lower-is-better metrics: negative delta favours EAF."""
    direction = METRIC_DIRECTIONS[metric]
    if not np.isfinite(delta):
        return dict(delta_direction="undefined", delta_favours_eaf=None)
    label = "eaf_higher" if delta > 0 else "eaf_lower" if delta < 0 else "equal"
    if direction == HIGHER:
        favours = None if delta == 0 else bool(delta > 0)
    elif direction == LOWER:
        favours = None if delta == 0 else bool(delta < 0)
    else:
        favours = None
    return dict(delta_direction=label, delta_favours_eaf=favours)


# --------------------------------------------------------------------------- config
@dataclass(frozen=True)
class SpatialConfig:
    n_neighbors: int = 6
    hotspot_q: float = 0.20
    boundary_grad_q: float = 0.20
    train_threshold: float | None = None   # train-derived, per program; passed by the caller
    min_spots: int = 10
    min_boundary_spots: int = 5
    min_moran_true: float = 0.05           # preservation undefined below this


@dataclass
class SlideRecord:
    slide_id: str
    patient_id: str
    coords: np.ndarray                     # (n, 2)
    truth: np.ndarray                      # (n,) ground-truth program score
    predictions: Mapping[str, Sequence[np.ndarray] | np.ndarray]  # rep -> (n,) or list per seed


# --------------------------------------------------------------------------- primitives
def _pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    da, db = float(a @ a), float(b @ b)
    if da <= 1e-24 or db <= 1e-24:
        return np.nan
    return float(a @ b / math.sqrt(da * db))


def _auroc(pos: np.ndarray, score: np.ndarray) -> float:
    n_pos = int(pos.sum())
    n_neg = len(pos) - n_pos
    ranks = rankdata(score)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _auprc(pos: np.ndarray, score: np.ndarray) -> float:
    """Average precision, tie-aware (equals sklearn.average_precision_score)."""
    order = np.argsort(-score, kind="stable")
    s, y = score[order], pos[order].astype(float)
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    tp = np.cumsum(y)[last]
    n_at = (last + 1).astype(float)
    precision, recall = tp / n_at, tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def _finite(name, arr):
    arr = np.asarray(arr, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def boundary_mask_threshold(truth, edges, threshold=None) -> np.ndarray:
    """Spots on an edge whose endpoints are on opposite sides of ``threshold``; truth only."""
    truth = np.asarray(truth, dtype=float)
    thr = float(np.median(truth)) if threshold is None else float(threshold)
    mask = np.zeros(len(truth), dtype=bool)
    if len(edges):
        side = truth >= thr
        cross = side[edges[:, 0]] != side[edges[:, 1]]
        mask[edges[cross].ravel()] = True
    return mask


def boundary_mask_gradient(truth, edges, q=0.20) -> np.ndarray:
    """Top-q spots by max |truth_i - truth_j| over graph neighbours; truth only."""
    truth = np.asarray(truth, dtype=float)
    mask = np.zeros(len(truth), dtype=bool)
    if len(edges) == 0:
        return mask
    diff = np.abs(truth[edges[:, 0]] - truth[edges[:, 1]])
    grad = np.zeros(len(truth))
    np.maximum.at(grad, edges[:, 0], diff)
    np.maximum.at(grad, edges[:, 1], diff)
    cut = np.quantile(grad, 1.0 - q)
    return (grad >= cut) & (grad > 0)


def hotspot_labels(truth, q=0.20, threshold=None) -> np.ndarray:
    """Hotspot = top-q of the slide's own truth (threshold None) or truth >= global threshold."""
    truth = np.asarray(truth, dtype=float)
    cut = np.quantile(truth, 1.0 - q) if threshold is None else float(threshold)
    return truth >= cut


class SlideGeometry:
    """Ground-truth-only derived structures for one slide (computed once, shared by reps)."""

    def __init__(self, coords, truth, config: SpatialConfig):
        self.n = len(truth)
        self.too_few = self.n < config.min_spots
        self.constant_truth = bool(np.ptp(truth) <= 1e-12) if self.n else True
        self.edges = np.empty((0, 2), dtype=int) if self.too_few else spatial_edges(coords, config.n_neighbors)
        self.moran_true = np.nan if (self.too_few or self.constant_truth) else moran(truth, self.edges)
        self.boundary = boundary_mask_threshold(truth, self.edges, config.train_threshold)
        self.boundary_grad = boundary_mask_gradient(truth, self.edges, config.boundary_grad_q)
        self.hot_q = hotspot_labels(truth, config.hotspot_q)
        self.hot_thr = None if config.train_threshold is None else hotspot_labels(truth, threshold=config.train_threshold)


def slide_metrics(truth, prediction, coords=None, config: SpatialConfig = SpatialConfig(), *, geometry=None):
    """Per-slide metrics. Returns (values, reasons); NaN always has a reason code."""
    truth = _finite("truth", truth)
    prediction = _finite("prediction", prediction)
    if truth.shape != prediction.shape or truth.ndim != 1:
        raise ValueError("truth and prediction must be 1-D and equal length")
    geo = geometry or SlideGeometry(np.asarray(coords, dtype=float), truth, config)
    values = {m: np.nan for m in SLIDE_METRICS}
    reasons: dict[str, str] = {}

    def fail(names, why):
        for m in names:
            reasons[m] = why

    if geo.too_few:
        fail(SLIDE_METRICS, "too_few_spots")
        return values, reasons
    const_pred = bool(np.ptp(prediction) <= 1e-12)
    values["rmse"] = float(np.sqrt(np.mean((prediction - truth) ** 2)))
    if geo.constant_truth or const_pred:
        why = "constant_truth" if geo.constant_truth else "constant_prediction"
        fail(("pearson", "spearman"), why)
    else:
        values["pearson"] = _pearson(truth, prediction)
        values["spearman"] = _pearson(rankdata(truth), rankdata(prediction))
    err2 = (prediction - truth) ** 2
    for name, mask in (("edge_rmse", geo.boundary), ("edge_rmse_grad", geo.boundary_grad)):
        if len(geo.edges) == 0:
            reasons[name] = "no_edges"
        elif mask.sum() < config.min_boundary_spots:
            reasons[name] = "too_few_boundary_spots"
        else:
            values[name] = float(np.sqrt(err2[mask].mean()))
    # Moran
    if geo.constant_truth:
        fail(("moran_abs_error", "moran_preservation", "moran_preservation_abs_dev"), "constant_truth")
    elif len(geo.edges) == 0:
        fail(("moran_abs_error", "moran_preservation", "moran_preservation_abs_dev"), "no_edges")
    elif const_pred:
        fail(("moran_abs_error", "moran_preservation", "moran_preservation_abs_dev"), "constant_prediction")
    else:
        mp = moran(prediction, geo.edges)
        values["moran_abs_error"] = float(abs(mp - geo.moran_true))
        if geo.moran_true >= config.min_moran_true:
            values["moran_preservation"] = float(mp / geo.moran_true)
            values["moran_preservation_abs_dev"] = abs(values["moran_preservation"] - 1.0)
        else:
            fail(("moran_preservation", "moran_preservation_abs_dev"), "moran_true_not_positive")
    # hotspots
    for suffix, labels in (("q", geo.hot_q), ("thr", geo.hot_thr)):
        names = (f"hotspot_auroc_{suffix}", f"hotspot_auprc_{suffix}")
        if labels is None:
            fail(names, "threshold_missing")
        elif labels.all() or not labels.any():
            fail(names, "single_class_hotspot")
        elif const_pred:
            fail(names, "constant_prediction")
        else:
            values[names[0]] = _auroc(labels, prediction)
            values[names[1]] = _auprc(labels, prediction)
    return values, reasons


# --------------------------------------------------------------------------- bootstrap
def _as_seed_list(x) -> list[np.ndarray]:
    if isinstance(x, np.ndarray) and x.ndim == 1:
        return [x]
    return [np.asarray(v, dtype=float) for v in x]


def _pearson_from_sums(n, sx, sy, sxx, syy, sxy):
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = sxy - sx * sy / n
        vx = sxx - sx * sx / n
        vy = syy - sy * sy / n
        r = cov / np.sqrt(vx * vy)
    return np.where((n > 1) & (vx > 1e-12) & (vy > 1e-12), r, np.nan)


def _sums(x_list, y_list, patient_idx, n_patients):
    s = np.zeros((n_patients, 7))
    for x, y, p in zip(x_list, y_list, patient_idx):
        s[p] += (len(x), x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum(), ((x - y) ** 2).sum())
    return s


def paired_patient_bootstrap(
    slides: Sequence[SlideRecord],
    *,
    rep_a: str = "full",
    rep_b: str = "eaf",
    config: SpatialConfig = SpatialConfig(),
    n_bootstrap: int = 2000,
    seed: int = 0,
    metrics: Sequence[str] | None = None,
    ci: float = 0.95,
    min_patients: int = 2,
) -> dict[str, Any]:
    """Patient-clustered paired bootstrap of delta = rep_b - rep_a (same spots for both).

    One shared multinomial patient draw for both representations and all probe seeds.
    Returns ``{"metrics": {name: {...}}, "n_patients", "n_slides", "n_bootstrap", ...}``.
    """
    if not slides:
        raise ValueError("no slides")
    metrics = tuple(metrics) if metrics is not None else BOOTSTRAP_METRICS
    unknown = set(metrics) - set(BOOTSTRAP_METRICS)
    if unknown:
        raise ValueError(f"unknown metrics {sorted(unknown)}")
    patients = sorted({s.patient_id for s in slides})
    pidx_of = {p: i for i, p in enumerate(patients)}
    P = len(patients)
    slide_p = np.array([pidx_of[s.patient_id] for s in slides])
    S = len(slides)
    preds = {rep: [_as_seed_list(s.predictions[rep]) for s in slides] for rep in (rep_a, rep_b)}
    n_seeds = {len(x) for rep in preds for x in preds[rep]}
    if len(n_seeds) != 1:
        raise ValueError("every slide/representation must provide the same number of probe seeds")
    n_seeds = n_seeds.pop()
    truths = [_finite("truth", s.truth) for s in slides]

    geos = [SlideGeometry(np.asarray(s.coords, float), t, config) for s, t in zip(slides, truths)]
    slide_metric_names = [m for m in metrics if m in SLIDE_METRICS]
    # values[rep][metric] -> (S, n_seeds)
    vals = {rep: {m: np.full((S, n_seeds), np.nan) for m in slide_metric_names} for rep in preds}
    reason_counts: dict[str, dict[str, dict[str, int]]] = {rep: {m: {} for m in slide_metric_names} for rep in preds}
    for rep in preds:
        for i in range(S):
            for k in range(n_seeds):
                v, r = slide_metrics(truths[i], _finite("prediction", preds[rep][i][k]), None, config, geometry=geos[i])
                for m in slide_metric_names:
                    vals[rep][m][i, k] = v[m]
                    if m in r:
                        reason_counts[rep][m][r[m]] = reason_counts[rep][m].get(r[m], 0) + 1

    membership = np.zeros((P, S))
    membership[slide_p, np.arange(S)] = 1.0

    # patient-level per-metric arrays: d (P,), a (P,), b (P,), valid (P,)
    per_metric: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for m in slide_metric_names:
        pat = {}
        for rep in preds:
            v = vals[rep][m]                      # (S, K)
            ok = np.isfinite(v)
            num = membership @ np.where(ok, v, 0.0)
            cnt = membership @ ok.astype(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                pat[rep] = np.where(cnt > 0, num / cnt, np.nan)   # (P, K)
        good = np.isfinite(pat[rep_a]).all(1) & np.isfinite(pat[rep_b]).all(1)
        a = np.where(good, pat[rep_a].mean(1), 0.0)
        b = np.where(good, pat[rep_b].mean(1), 0.0)
        per_metric[m] = (b - a, a, b, good.astype(float))

    rng = np.random.default_rng(seed)
    W = draw_patient_weights(P, n_bootstrap, rng)          # (B, P), shared by everything
    lo_q, hi_q = 50 * (1 - ci), 50 * (1 + ci)
    out: dict[str, dict[str, Any]] = {}

    def summarize(m, point_a, point_b, rep_delta, n_valid_patients, slide_reasons, valid_rep):
        delta = point_b - point_a
        row = dict(metric=m, direction=METRIC_DIRECTIONS[m], full=point_a, eaf=point_b, delta=delta,
                   n_patients_valid=int(n_valid_patients), n_bootstrap=n_bootstrap,
                   n_valid_replicates=int(valid_rep.sum()), n_invalid_replicates=int((~valid_rep).sum()),
                   invalid_reasons={}, slide_nan_reasons=slide_reasons)
        if (~valid_rep).any():
            row["invalid_reasons"] = {"no_valid_patients_in_draw": int((~valid_rep).sum())}
        row.update(delta_labels(m, delta))
        if n_valid_patients < min_patients or valid_rep.sum() < 2:
            row.update(ci_low=np.nan, ci_high=np.nan, status="insufficient_patients",
                       ci_excludes_zero=None)
        else:
            lo, hi = np.percentile(rep_delta[valid_rep], [lo_q, hi_q])
            row.update(ci_low=float(lo), ci_high=float(hi), status="ok",
                       ci_excludes_zero=bool(lo > 0 or hi < 0))
        out[m] = row

    ones = np.ones(P)
    for m in slide_metric_names:
        d, a, b, good = per_metric[m]
        den_pt = good.sum()
        den = W @ good
        with np.errstate(divide="ignore", invalid="ignore"):
            rep = (W @ d) / den
        pa = float(a.sum() / den_pt) if den_pt else np.nan
        pb = float(b.sum() / den_pt) if den_pt else np.nan
        reasons = {r: {**reason_counts[rep_a][m]}.get(r, 0) + reason_counts[rep_b][m].get(r, 0)
                   for r in set(reason_counts[rep_a][m]) | set(reason_counts[rep_b][m])}
        summarize(m, pa, pb, rep, den_pt, reasons, den > 0)

    pooled = [m for m in metrics if m in POOLED_METRICS]
    if pooled:
        def pooled_values(kind, rep_name, k, weights):
            xs = truths
            ys = [preds[rep_name][i][k] for i in range(S)]
            if kind == "pooled_spearman":
                allx = rankdata(np.concatenate(xs)); ally = rankdata(np.concatenate(ys))
                cut = np.cumsum([0] + [len(x) for x in xs])
                xs = [allx[cut[i]:cut[i + 1]] for i in range(S)]
                ys = [ally[cut[i]:cut[i + 1]] for i in range(S)]
            st = _sums(xs, ys, slide_p, P)
            tot = weights @ st                                  # (B or 1, 7)
            if kind == "pooled_rmse":
                with np.errstate(divide="ignore", invalid="ignore"):
                    return np.sqrt(tot[:, 6] / tot[:, 0])
            return _pearson_from_sums(*(tot[:, j] for j in range(6)))
        for m in pooled:
            reps_a = np.mean([pooled_values(m, rep_a, k, W) for k in range(n_seeds)], axis=0)
            reps_b = np.mean([pooled_values(m, rep_b, k, W) for k in range(n_seeds)], axis=0)
            pt_a = float(np.mean([pooled_values(m, rep_a, k, ones[None])[0] for k in range(n_seeds)]))
            pt_b = float(np.mean([pooled_values(m, rep_b, k, ones[None])[0] for k in range(n_seeds)]))
            rep = reps_b - reps_a
            summarize(m, pt_a, pt_b, rep, P, {}, np.isfinite(rep))
    return dict(metrics=out, n_patients=P, n_slides=S, n_bootstrap=n_bootstrap, n_seeds=n_seeds,
                seed=seed, reps=(rep_a, rep_b), delta="eaf - full", patient_multiplicities=W, config=config.__dict__,
                patient_ids=patients)


# --------------------------------------------------------------------------- ridge probe
@dataclass
class RidgeFit:
    scaler: StandardScaler
    model: Ridge
    alpha: float
    cv_table: list[dict[str, float]]
    oof_prediction: np.ndarray          # out-of-fold predictions at the chosen alpha (train rows)
    cv_pearson: float                   # patient-grouped CV Pearson on TRAIN at chosen alpha (pooled OOF)
    n_splits: int

    def predict(self, X) -> np.ndarray:
        return self.model.predict(self.scaler.transform(np.asarray(X, dtype=float)))


def fit_ridge_select_alpha(X_train, y_train, groups_train, alphas=DEFAULT_ALPHAS, n_splits=5) -> RidgeFit:
    """Choose ridge alpha ONLY by patient-grouped CV inside the TRAIN set.

    By design there is no test-set argument: test data can only meet the returned model
    through ``RidgeFit.predict``. Standardization is fit on the train (fold-train inside CV)
    rows only. Selection: lowest mean-over-folds MSE; ties -> larger alpha. Deterministic
    (GroupKFold without shuffling).
    """
    X = _finite("X_train", X_train)
    y = _finite("y_train", y_train).ravel()
    groups = np.asarray(groups_train)
    if X.ndim != 2 or len(X) != len(y) or len(y) != len(groups):
        raise ValueError("X_train (n,d), y_train (n,), groups_train (n,) must align")
    alphas = tuple(sorted(float(a) for a in alphas))
    if not alphas or any(not np.isfinite(a) or a <= 0 for a in alphas):
        raise ValueError("alphas must be finite and positive")
    n_groups = len(np.unique(groups))
    n_splits = min(int(n_splits), n_groups)
    if n_splits < 2:
        raise ValueError("need at least 2 training patients for grouped CV")
    folds = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
    table, oofs = [], {}
    for alpha in alphas:
        oof = np.empty(len(y))
        fold_mse = []
        for tr, va in folds:
            sc = StandardScaler().fit(X[tr])
            mdl = Ridge(alpha=alpha).fit(sc.transform(X[tr]), y[tr])
            oof[va] = mdl.predict(sc.transform(X[va]))
            fold_mse.append(float(np.mean((oof[va] - y[va]) ** 2)))
        oofs[alpha] = oof
        table.append(dict(alpha=alpha, cv_mse=float(np.mean(fold_mse)), cv_pearson=_pearson(oof, y)))
    best = min(table, key=lambda r: (r["cv_mse"], -r["alpha"]))
    scaler = StandardScaler().fit(X)
    model = Ridge(alpha=best["alpha"]).fit(scaler.transform(X), y)
    return RidgeFit(scaler, model, best["alpha"], table, oofs[best["alpha"]], best["cv_pearson"], n_splits)


def bootstrap_cv_pearson_ci(oof_prediction, y, groups, *, n_bootstrap=2000, seed=0, ci=0.95):
    """Patient-clustered bootstrap CI of the pooled out-of-fold Pearson (train-side, Full)."""
    o = np.asarray(oof_prediction, float); y = np.asarray(y, float).ravel()
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    P = len(uniq)
    st = np.zeros((P, 6))
    np.add.at(st, inv, np.stack([np.ones(len(y)), y, o, y * y, o * o, y * o], axis=1))
    W = draw_patient_weights(P, n_bootstrap, np.random.default_rng(seed))
    tot = W @ st
    r = _pearson_from_sums(*(tot[:, j] for j in range(6)))
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return dict(low=np.nan, high=np.nan, n_valid=int(len(r)))
    lo, hi = np.percentile(r, [50 * (1 - ci), 50 * (1 + ci)])
    return dict(low=float(lo), high=float(hi), n_valid=int(len(r)))


# --------------------------------------------------------------------------- informativeness
def classify_program_informativeness(
    full_train_side_cv_pearson: float,
    full_test_pearson_ci_low: float | None = None,
    *,
    full_train_side_ci_low: float | None = None,
    min_cv_pearson: float = 0.30,
    min_ci_low: float = 0.10,
    use_test_side: bool = False,
    full_test_pearson: float | None = None,
) -> dict[str, Any]:
    """'informative' vs 'weak_signal', from the FULL representation only (never delta-EAF).

    Default rule (train-side only): informative iff Full patient-grouped CV Pearson on the
    TRAIN set >= ``min_cv_pearson`` (0.30) AND its lower 95 % patient-bootstrap bound
    ``full_train_side_ci_low`` > ``min_ci_low`` (0.10). Train-side only by default because
    a test-side rule would let the very data used to compare Full and EAF decide which
    programs are 'informative' (selection on the outcome). ``use_test_side=True`` swaps in
    (``full_test_pearson`` >= min_cv_pearson, ``full_test_pearson_ci_low`` > min_ci_low)
    as an explicitly flagged alternative. Every program is kept; only the label changes.
    Missing/NaN inputs never pass: label 'weak_signal' with reason 'input_unavailable'.
    """
    if use_test_side:
        r, lo, side = full_test_pearson, full_test_pearson_ci_low, "test"
    else:
        r, lo, side = full_train_side_cv_pearson, full_train_side_ci_low, "train"
    reasons = []
    if r is None or not np.isfinite(r):
        reasons.append("input_unavailable:pearson")
    elif r < min_cv_pearson:
        reasons.append(f"pearson<{min_cv_pearson}")
    if lo is None or not np.isfinite(lo):
        reasons.append("input_unavailable:ci_low")
    elif not lo > min_ci_low:
        reasons.append(f"ci_low<={min_ci_low}")
    return dict(label="informative" if not reasons else "weak_signal", reasons=reasons, side=side,
                pearson=None if r is None else float(r), ci_low=None if lo is None else float(lo),
                thresholds=dict(min_cv_pearson=min_cv_pearson, min_ci_low=min_ci_low),
                rule="full_only_train_side" if not use_test_side else "full_only_test_side")
