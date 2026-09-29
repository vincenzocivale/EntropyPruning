"""Frozen ``hest_spatial_v1`` protocol: Full CONCH v1.5 vs Tile-EAF spot embeddings.

Everything scientific is frozen in ``configs/evaluation/hest_spatial_v1.toml`` (see its header).
This module holds the pure / testable pieces plus the orchestration ``run_protocol``; the CLI,
run-directory markers and dry-run printing live in ``scripts/evaluation/evaluate_hest_spatial.py``.

Reused (never reimplemented): ``spatial_metrics`` (slide_metrics through paired_patient_bootstrap,
fit_ridge_select_alpha, bootstrap_cv_pearson_ci, classify_program_informativeness, delta_labels,
DEFAULT_ALPHAS), ``src.evaluation.spatial.data`` (strict spots / GMT readers, sha256) and the
chunked npz member reader of ``hest_audit``.

Leakage design: the fit stages (``fit_program_scorer``, ``fit_ridge_select_alpha``) receive ONLY
train rows; evaluation rows enter solely through ``.transform`` / ``.predict``. Splits are by
patient; random spot-level splits are rejected by ``assert_no_random_spot_split``.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import time
import tomllib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from src.evaluation.spatial.data import identifiers, read_signatures, read_spots, sha256
from src.wsi_pipeline import spatial_metrics as sm
from src.wsi_pipeline.hest_audit import _npz_member_reader
from src.wsi_pipeline.spatial_metrics import (
    DEFAULT_ALPHAS, SlideRecord, SpatialConfig, bootstrap_cv_pearson_ci,
    classify_program_informativeness, delta_labels, fit_ridge_select_alpha, paired_patient_bootstrap,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "evaluation" / "hest_spatial_v1.toml"
DEFAULT_OUT_SUBPATH = Path("results/wsi_evaluation/hest_spatial/hest_spatial_v1")
REPS = ("full", "eaf")
PRIMARY_ANALYSIS = "primary_test_split"
CV_ANALYSIS = "secondary_patient_cv"
ANALYSES = (PRIMARY_ANALYSIS, CV_ANALYSIS)
METRIC_LIB_NAME = {"hotspot_auroc": "hotspot_auroc_q"}     # reported name -> library name
WEAK = "weak_signal"
INFORMATIVE = "informative"


class ProtocolError(RuntimeError):
    """Hard protocol violation (leakage, pairing, random split ...)."""


class PairingError(ProtocolError):
    pass


# ------------------------------------------------------------------ config / io helpers
def expand_env(value: str) -> Path:
    out = os.path.expandvars(str(value))
    if "$" in out:
        raise ProtocolError(f"unresolved environment variable in path {value!r}")
    return Path(out)


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    path = Path(path)
    cfg = tomllib.loads(path.read_text())
    cfg["_path"] = str(path)
    cfg["_sha256"] = sha256(path)
    if tuple(float(a) for a in cfg["probe"]["alphas"]) != tuple(float(a) for a in DEFAULT_ALPHAS):
        raise ProtocolError("config probe.alphas must equal spatial_metrics.DEFAULT_ALPHAS")
    return cfg


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def default_out_root() -> Path:
    return Path(os.environ["EAF_WSI_ROOT"]) / DEFAULT_OUT_SUBPATH


def run_dir_name(cfg: dict[str, Any], stamp: str | None = None) -> str:
    return f"{stamp or utc_stamp()}__full_vs_{cfg['protocol']['representation']}"


def metric_tiers(cfg: dict[str, Any]) -> dict[str, str]:
    tiers = {m: "primary" for m in cfg["metrics"]["primary"]}
    tiers.update({m: "secondary" for m in cfg["metrics"]["secondary"]})
    return tiers


# ------------------------------------------------------------------ splits / guards
def assert_patient_disjoint(a, b, label: str = "") -> None:
    overlap = sorted(set(map(str, a)) & set(map(str, b)))
    if overlap:
        raise ProtocolError(f"patient overlap between splits {label}: {overlap[:5]} ({len(overlap)} patients)")


def assert_no_random_spot_split(spots: pd.DataFrame, split_col: str = "split") -> None:
    """Every patient (hence every slide) lies wholly in ONE split; else the split is spot-level."""
    if (spots.groupby("patient_id")[split_col].nunique() > 1).any():
        raise ProtocolError("random spot-level split detected: a patient has spots in several splits")
    if (spots.groupby("slide_id")[split_col].nunique() > 1).any():
        raise ProtocolError("random spot-level split detected: a slide has spots in several splits")
    if (spots.groupby("slide_id").patient_id.nunique() > 1).any():
        raise ProtocolError("a slide maps to several patients")


def load_split_json(path: str | Path) -> dict[str, str]:
    data = json.loads(Path(path).read_text())
    return {str(k): str(v) for k, v in data["patient_to_split"].items()}


def cohort_view(spots: pd.DataFrame, spots_cohort: str, patient_to_split: dict[str, str]) -> pd.DataFrame:
    """Rows of ONE cohort (never pooled with another), split taken unchanged from split.json."""
    sub = spots[spots.cohort == spots_cohort].copy()
    if sub.empty:
        raise ProtocolError(f"cohort {spots_cohort!r} has no spots")
    sub["_row"] = sub.index.to_numpy()
    sub = sub.reset_index(drop=True)
    assert_no_random_spot_split(sub)
    for pid, sp in sub.groupby("patient_id").split.first().items():
        if patient_to_split.get(pid) != sp:
            raise ProtocolError(f"split.json disagrees with spots.csv for patient {pid}: "
                                f"{patient_to_split.get(pid)!r} vs {sp!r}")
    train, val, test = (set(sub.patient_id[sub.split == s]) for s in ("train", "validation", "test"))
    assert_patient_disjoint(train, val, "train/validation")
    assert_patient_disjoint(train, test, "train/test")
    assert_patient_disjoint(val, test, "validation/test")
    return sub


def patient_cv_folds(patients: Sequence[str], n_folds: int, seed: int) -> list[tuple[list[str], list[str]]]:
    """Deterministic patient-grouped rotation: [(train_patients, test_patients)] per fold."""
    uniq = np.array(sorted(set(map(str, patients))))
    if n_folds < 2 or n_folds > len(uniq):
        raise ProtocolError(f"need 2 <= n_folds <= n_patients ({len(uniq)}), got {n_folds}")
    order = uniq.copy()
    np.random.default_rng(seed).shuffle(order)
    test_sets = [sorted(map(str, f)) for f in np.array_split(order, n_folds)]
    folds = []
    for test in test_sets:
        train = sorted(set(uniq) - set(test))
        assert_patient_disjoint(train, test, "cv fold")
        folds.append((train, test))
    covered = sorted(p for _, t in folds for p in t)
    if covered != sorted(uniq):
        raise ProtocolError("CV folds do not cover every patient exactly once")
    return folds


# ------------------------------------------------------------------ expression (streamed)
def read_expression_subset(path: str | Path, wanted_genes: Sequence[str], chunk_rows: int = 1024) -> dict[str, Any]:
    """Stream the (possibly 27 GB, deflate-compressed) dense counts matrix once.

    Only the wanted gene columns are kept, plus the per-row library size over ALL genes.
    Peak memory ~ one chunk (chunk_rows x n_genes x 4 B).
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        spot_id = identifiers(z["spot_id"], "spot_id")
        genes = identifiers(z["genes"], "genes")
    zf, fh, shape, fortran, dtype = _npz_member_reader(path, "expression")
    try:
        if fortran:
            raise ProtocolError("fortran-ordered expression matrix is not supported")
        n, g = shape
        if n != len(spot_id) or g != len(genes):
            raise ProtocolError("expression shape inconsistent with spot_id / genes")
        pos = {x: i for i, x in enumerate(genes)}
        present = sorted({x for x in wanted_genes if x in pos}, key=lambda x: pos[x])
        cols = np.array([pos[x] for x in present], dtype=int)
        totals = np.zeros(n, dtype=np.float64)
        sub = np.zeros((n, len(cols)), dtype=np.float32)
        item = np.dtype(dtype).itemsize
        row = 0
        while row < n:
            k = min(chunk_rows, n - row)
            buf = fh.read(k * g * item)
            chunk = np.frombuffer(buf, dtype=dtype, count=k * g).reshape(k, g)
            if not np.isfinite(chunk).all() or (chunk < 0).any():
                raise ProtocolError("expression has non-finite or negative counts")
            totals[row:row + k] = chunk.sum(axis=1, dtype=np.float64)
            if len(cols):
                sub[row:row + k] = chunk[:, cols]
            row += k
    finally:
        fh.close()
        zf.close()
    return dict(spot_id=spot_id, genes=present, counts=sub, totals=totals, n_genes_file=int(g))


def log1p_cp10k(counts: np.ndarray, totals: np.ndarray) -> np.ndarray:
    totals = np.asarray(totals, dtype=np.float64)
    if (totals <= 0).any():
        raise ProtocolError("zero-library spots must be removed before evaluation")
    return np.log1p(np.asarray(counts, dtype=np.float64) / totals[:, None] * 10000.0)


# ------------------------------------------------------------------ program scores (train-only fit)
@dataclass
class ProgramScorer:
    """Frozen per-gene standardisation + program weights, fitted on TRAIN rows only."""
    genes: list[str]
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray                 # (n_genes, n_included)
    names: list[str]                    # included programs, column order of ``weights``
    status: dict[str, dict[str, Any]]
    n_fit_rows: int

    def transform(self, expr: np.ndarray) -> np.ndarray:
        return ((np.asarray(expr, dtype=np.float64) - self.mean) / self.scale) @ self.weights


def fit_program_scorer(expr_train: np.ndarray, genes: Sequence[str], signatures: dict[str, dict],
                       program_names: Sequence[str], min_coverage: float = 0.8) -> ProgramScorer:
    """Same definition as ``evaluation.spatial.data.program_targets`` but never raises on a skipped
    program (status is recorded) and never sees anything except the rows passed in."""
    if not 0 < min_coverage <= 1:
        raise ValueError("min_coverage must be in (0, 1]")
    expr_train = np.asarray(expr_train, dtype=np.float64)
    genes = list(genes)
    mean = expr_train.mean(axis=0) if len(genes) else np.zeros(0)
    scale = expr_train.std(axis=0) if len(genes) else np.zeros(0)
    lookup = {x: i for i, x in enumerate(genes)}
    cols, names, status = [], [], {}
    for name in program_names:
        declared = list(signatures[name]["genes"])
        present = [x for x in declared if x in lookup]
        usable = [x for x in present if scale[lookup[x]] > 1e-12]
        coverage = len(usable) / len(declared)
        included = coverage >= min_coverage
        status[name] = dict(n_declared=len(declared), n_present=len(present), n_usable=len(usable),
                            coverage=coverage, included=bool(included),
                            missing=sorted(set(declared) - set(present)),
                            constant_in_train=sorted(set(present) - set(usable)))
        if included:
            w = np.zeros(len(genes))
            w[[lookup[x] for x in usable]] = 1.0 / len(usable)
            cols.append(w)
            names.append(name)
    weights = np.stack(cols, axis=1) if cols else np.zeros((len(genes), 0))
    return ProgramScorer(genes, mean, np.where(scale > 1e-12, scale, 1.0), weights, names, status,
                         int(len(expr_train)))


# ------------------------------------------------------------------ split engine
@dataclass
class SplitOutput:
    scorer: ProgramScorer
    y_train: np.ndarray                                     # (n_train, n_programs)
    train_groups: np.ndarray
    thresholds: dict[str, float]                            # program -> train median score
    fits: dict[tuple[str, str], Any]                        # (program, rep) -> RidgeFit
    y_eval: dict[str, np.ndarray]                           # eval name -> (n, n_programs)
    preds: dict[tuple[str, str], dict[str, np.ndarray]]     # (program, rep) -> eval name -> (n,)
    audit: dict[str, Any] = field(default_factory=dict)


def run_split(X: dict[str, np.ndarray], expr: np.ndarray, genes: Sequence[str], signatures: dict[str, dict],
              program_names: Sequence[str], patients: np.ndarray, train_mask: np.ndarray,
              eval_masks: dict[str, np.ndarray], *, alphas: Sequence[float] = DEFAULT_ALPHAS,
              cv_splits: int = 5, min_coverage: float = 0.8, reps: Sequence[str] = REPS) -> SplitOutput:
    """Fit on train rows, predict eval rows. Train/eval patient sets must be disjoint (hard error).

    Fit inputs are sliced to ``train_mask`` BEFORE any statistic is computed, so eval rows
    cannot influence the scorer, the scaler, the ridge or the alpha selection.
    """
    patients = np.asarray(patients).astype(str)
    train_mask = np.asarray(train_mask, dtype=bool)
    for name, m in eval_masks.items():
        assert_patient_disjoint(patients[train_mask], patients[np.asarray(m, bool)], f"train/{name}")
    scorer = fit_program_scorer(expr[train_mask], genes, signatures, program_names, min_coverage)
    y_train = scorer.transform(expr[train_mask])
    y_eval = {name: scorer.transform(expr[np.asarray(m, bool)]) for name, m in eval_masks.items()}
    groups = patients[train_mask]
    thresholds = {p: float(np.median(y_train[:, j])) for j, p in enumerate(scorer.names)}
    fits, preds = {}, {}
    scaler_ok = alpha_ok = True
    for j, prog in enumerate(scorer.names):
        for rep in reps:
            Xtr = np.asarray(X[rep][train_mask], dtype=np.float64)
            fit = fit_ridge_select_alpha(Xtr, y_train[:, j], groups, alphas, cv_splits)
            fits[(prog, rep)] = fit
            preds[(prog, rep)] = {name: fit.predict(X[rep][np.asarray(m, bool)]) for name, m in eval_masks.items()}
            scaler_ok &= bool(fit.scaler.n_samples_seen_ == len(Xtr) and np.allclose(fit.scaler.mean_, Xtr.mean(0)))
            alpha_ok &= bool(len(fit.oof_prediction) == len(Xtr))
    stats_ok = bool(scorer.n_fit_rows == int(train_mask.sum())
                    and np.allclose(scorer.mean, np.asarray(expr[train_mask], dtype=np.float64).mean(0)))
    audit = dict(scaler_fit_on_train_only=scaler_ok, alpha_selected_on_train_only=alpha_ok,
                 program_stats_fit_on_train_only=stats_ok, n_train_spots=int(train_mask.sum()),
                 n_train_patients=int(len(set(groups))))
    return SplitOutput(scorer, y_train, groups, thresholds, fits, y_eval, preds, audit)


# ------------------------------------------------------------------ metrics stage
def _slide_records(sp: pd.DataFrame, truth: np.ndarray, pred: dict[str, np.ndarray],
                   thr_row: np.ndarray) -> list[SlideRecord]:
    """Shift truth/preds by the train-derived threshold (all metrics are shift-invariant)."""
    recs = []
    xy = sp[["x", "y"]].to_numpy(dtype=float)
    for slide, idx in sp.groupby("slide_id", sort=True).indices.items():
        recs.append(SlideRecord(slide_id=str(slide), patient_id=str(sp.patient_id.iloc[idx[0]]),
                                coords=xy[idx], truth=truth[idx] - thr_row[idx],
                                predictions={r: pred[r][idx] - thr_row[idx] for r in pred}))
    return recs


def evaluate_paired(sp: pd.DataFrame, truth: np.ndarray, pred_full: np.ndarray, pred_eaf: np.ndarray,
                    thr_row: np.ndarray, cfg: dict[str, Any], n_bootstrap: int | None = None) -> dict[str, Any]:
    """Patient-clustered paired bootstrap (ONE shared draw) via the metrics library."""
    b = cfg["bootstrap"]
    metrics = [METRIC_LIB_NAME.get(m, m) for m in cfg["metrics"]["primary"] + cfg["metrics"]["secondary"]]
    recs = _slide_records(sp.reset_index(drop=True), np.asarray(truth, float),
                          {"full": np.asarray(pred_full, float), "eaf": np.asarray(pred_eaf, float)},
                          np.asarray(thr_row, float))
    res = paired_patient_bootstrap(recs, rep_a="full", rep_b="eaf", config=SpatialConfig(train_threshold=0.0),
                                   n_bootstrap=int(n_bootstrap or b["n_bootstrap"]), seed=int(b["seed"]),
                                   metrics=metrics, ci=float(b["ci"]))
    res["n_spots"] = int(len(sp))
    res["n_distinct_patient_resamples"] = int(np.unique(res["patient_multiplicities"], axis=0).shape[0])
    return res


def patient_mean_metrics(sp: pd.DataFrame, truth, pred, thr: float, names=("pearson", "spearman", "rmse")) -> dict:
    """Plain (no bootstrap) patient-mean metrics; used for validation sanity reporting only."""
    sp = sp.reset_index(drop=True)
    truth, pred = np.asarray(truth, float) - thr, np.asarray(pred, float) - thr
    xy = sp[["x", "y"]].to_numpy(float)
    per_patient: dict[str, list[dict]] = {}
    for slide, idx in sp.groupby("slide_id", sort=True).indices.items():
        v, _ = sm.slide_metrics(truth[idx], pred[idx], xy[idx], SpatialConfig(train_threshold=0.0))
        per_patient.setdefault(str(sp.patient_id.iloc[idx[0]]), []).append(v)
    out = {}
    for m in names:
        vals = [np.nanmean([s[m] for s in sl]) if np.isfinite([s[m] for s in sl]).any() else np.nan
                for sl in per_patient.values()]
        out[m] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
    return out


def paired_rows(res: dict[str, Any], *, cohort: str, analysis: str, program: str, informativeness: str,
                cfg: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    """(paired_deltas rows, task_results rows) for one cohort/analysis/program."""
    tiers = metric_tiers(cfg)
    rel_min = int(cfg["bootstrap"]["min_patients_reliable_ci"])
    lib2rep = {METRIC_LIB_NAME.get(m, m): m for m in tiers}
    paired, tasks = [], []
    for lib, row in res["metrics"].items():
        name = lib2rep[lib]
        reliability = "ok" if res["n_patients"] >= rel_min else "wide_unstable_few_patients"
        paired.append(dict(
            program=program, level="tile", cohort=cohort, analysis=analysis, metric=name,
            metric_tier=tiers[name], mean_full=row["full"], mean_eaf=row["eaf"], delta_mean=row["delta"],
            delta_direction=row["delta_direction"], delta_favours_eaf=row["delta_favours_eaf"],
            ci_low=row["ci_low"], ci_high=row["ci_high"], n_patients=res["n_patients"], n_slides=res["n_slides"],
            n_spots=res["n_spots"], n_bootstrap_valid=row["n_valid_replicates"],
            n_bootstrap_invalid=row["n_invalid_replicates"],
            invalid_reasons=json.dumps(row["invalid_reasons"], sort_keys=True),
            informativeness=informativeness, n_patients_valid=row["n_patients_valid"], status=row["status"],
            n_distinct_patient_resamples=res["n_distinct_patient_resamples"], ci_reliability=reliability,
            slide_nan_reasons=json.dumps(row["slide_nan_reasons"], sort_keys=True)))
        for rep in REPS:
            tasks.append(dict(program=program, level="tile", cohort=cohort, analysis=analysis,
                              representation=rep, metric=name, metric_tier=tiers[name],
                              mean_over_seeds=row[rep], sd_across_seeds=float("nan"), n_seeds=1,
                              n_patients=res["n_patients"], n_slides=res["n_slides"], n_spots=res["n_spots"]))
    return paired, tasks


# ------------------------------------------------------------------ metrics self-check
def metrics_self_check(tol: float = 1e-9) -> dict[str, Any]:
    """Runtime check of the metrics library against independent references (embedded / numpy / sklearn)."""
    from sklearn.metrics import roc_auc_score
    checks: list[dict[str, Any]] = []

    def add(name, value, ref):
        diff = float(abs(value - ref))
        checks.append(dict(name=name, value=float(value), reference=float(ref), abs_diff=diff, ok=bool(diff <= tol)))

    # 1) Moran's I on a fixed 3x3 grid vs brute force (double loop over an explicit weight matrix)
    yy, xx = np.meshgrid(np.arange(3), np.arange(3), indexing="ij")
    grid = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
    z = np.array([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0])
    edges = sm.spatial_edges(grid, 6)
    W = np.zeros((9, 9))
    for i, j in edges:
        W[i, j] = W[j, i] = 1.0
    zc = z - z.mean()
    num = sum(W[i, j] * zc[i] * zc[j] for i in range(9) for j in range(9))
    brute = 9.0 / W.sum() * num / float((zc ** 2).sum())
    add("moran_3x3_grid_vs_bruteforce", sm.moran(z, edges), brute)
    # 2) slide_metrics on a fixed 1-D line of 20 spots vs numpy / sklearn
    rng = np.random.default_rng(12345)
    coords = np.column_stack([np.arange(20.0), np.zeros(20)])
    truth = rng.normal(size=20)
    pred = 0.6 * truth + rng.normal(size=20)
    vals, _ = sm.slide_metrics(truth, pred, coords, SpatialConfig())
    add("pearson_vs_numpy_corrcoef", vals["pearson"], np.corrcoef(truth, pred)[0, 1])
    add("rmse_vs_numpy", vals["rmse"], np.sqrt(np.mean((pred - truth) ** 2)))
    hot = truth >= np.quantile(truth, 0.8)
    add("hotspot_auroc_vs_sklearn", vals["hotspot_auroc_q"], roc_auc_score(hot, pred))
    tied = np.round(pred, 0)                       # heavy ties: tie-aware AUROC must still match sklearn
    v2, _ = sm.slide_metrics(truth, tied, coords, SpatialConfig())
    add("hotspot_auroc_with_ties_vs_sklearn", v2["hotspot_auroc_q"], roc_auc_score(hot, tied))
    # 3) moran_abs_error on the same line vs brute-force I (line graph: |i-j|<=2 -> exactly the library edges)
    n = 20
    Wl = (np.abs(np.subtract.outer(np.arange(n), np.arange(n))) <= 2).astype(float) - np.eye(n)

    def brute_i(v):
        c = v - v.mean()
        return n / Wl.sum() * float(c @ Wl @ c) / float(c @ c)
    add("moran_abs_error_line_vs_bruteforce", vals["moran_abs_error"], abs(brute_i(pred) - brute_i(truth)))
    return dict(passed=bool(all(c["ok"] for c in checks)), tolerance=tol, checks=checks)


# ------------------------------------------------------------------ embeddings / pairing
def load_embeddings(path: str | Path, spot_ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """(embeddings aligned to ``spot_ids`` as float32, ids as stored). Raises on any coverage mismatch."""
    with np.load(path, allow_pickle=False) as z:
        ids = identifiers(z["spot_id"], "spot_id")
        emb = np.asarray(z["embeddings"])
    if emb.ndim != 2 or emb.shape[0] != len(ids):
        raise ProtocolError(f"invalid embedding matrix in {path}")
    if not np.isfinite(emb).all():
        raise ProtocolError(f"non-finite embeddings in {path}")
    wanted = list(map(str, spot_ids))
    if set(wanted) != set(ids):
        raise PairingError(f"embedding ids of {path} do not equal the spots.csv ids "
                           f"(missing {len(set(wanted) - set(ids))}, extra {len(set(ids) - set(wanted))})")
    lookup = {k: i for i, k in enumerate(ids)}
    return emb[[lookup[k] for k in wanted]].astype(np.float32), ids


def check_pairing(ids_full: Sequence[str], ids_eaf: Sequence[str], spots: pd.DataFrame) -> dict[str, bool]:
    """Full and EAF must cover the identical spots (and therefore the identical patients)."""
    f, e = set(map(str, ids_full)), set(map(str, ids_eaf))
    if f != e:
        raise PairingError(f"Full/EAF spot sets differ: only_full={len(f - e)} only_eaf={len(e - f)}")
    pat = spots.set_index("spot_id").patient_id
    if set(pat.reindex(sorted(f)).dropna()) != set(pat.reindex(sorted(e)).dropna()):
        raise PairingError("Full/EAF patient sets differ")
    return dict(full_eaf_same_spots=True, full_eaf_same_patients=True)


# ------------------------------------------------------------------ orchestration
@dataclass
class Collected:
    paired: list[dict] = field(default_factory=list)
    tasks: list[dict] = field(default_factory=list)
    split_audit: list[dict] = field(default_factory=list)
    predictions: list[pd.DataFrame] = field(default_factory=list)
    qualitative: list[pd.DataFrame] = field(default_factory=list)
    validation: list[dict] = field(default_factory=list)
    program_summary: list[dict] = field(default_factory=list)
    exclusions: list[dict] = field(default_factory=list)
    probe_alphas: list[dict] = field(default_factory=list)
    spatial_audit: list[dict] = field(default_factory=list)
    n_cohort_program_analyses: int = 0


def _pred_frame(sp, cohort, analysis, fold, program, rep, y_true, y_pred) -> pd.DataFrame:
    return pd.DataFrame(dict(cohort=cohort, analysis=analysis, fold=fold, slide_id=sp.slide_id.to_numpy(),
                             spot_id=sp.spot_id.to_numpy(), patient_id=sp.patient_id.to_numpy(), program=program,
                             representation=rep, y_true=np.asarray(y_true, float), y_pred=np.asarray(y_pred, float)))


def _audit_row(cohort, analysis, fold, train_p, test_p, val_p, pairing, out: SplitOutput, no_random) -> dict:
    return dict(cohort=cohort, analysis=analysis, fold=fold, n_train_patients=len(train_p),
                n_test_patients=len(test_p), n_validation_patients=len(val_p),
                patient_overlap=len(set(train_p) & set(test_p)) + len(set(train_p) & set(val_p)),
                full_eaf_same_spots=pairing["full_eaf_same_spots"],
                full_eaf_same_patients=pairing["full_eaf_same_patients"],
                scaler_fit_on_train_only=out.audit["scaler_fit_on_train_only"],
                alpha_selected_on_train_only=out.audit["alpha_selected_on_train_only"],
                program_stats_fit_on_train_only=out.audit["program_stats_fit_on_train_only"],
                no_random_spot_split=bool(no_random), n_train_spots=out.audit["n_train_spots"])


def spatial_audit_rows(cohort: str, sub: pd.DataFrame, programs: dict[str, bool], n_missing_full: int,
                       n_missing_eaf: int) -> list[dict]:
    rows = []
    for split in ("train", "validation", "test", "ALL"):
        s = sub if split == "ALL" else sub[sub.split == split]
        row = dict(cohort=cohort, split=split, n_patients=s.patient_id.nunique(), n_slides=s.slide_id.nunique(),
                   n_spots=len(s), coordinates_available=bool(np.isfinite(s[["x", "y"]].to_numpy(float)).all()),
                   n_missing_full_embeddings=n_missing_full, n_missing_eaf_embeddings=n_missing_eaf)
        for p, ok in programs.items():
            row[f"target_defined_{p}"] = bool(ok)
        rows.append(row)
    return rows


def _split_masks(sub: pd.DataFrame) -> dict[str, np.ndarray]:
    return {s: (sub.split == s).to_numpy() for s in ("train", "validation", "test")}


def analyse_cohort(key: str, sub: pd.DataFrame, X: dict[str, np.ndarray], expr: np.ndarray, genes: Sequence[str],
                   signatures: dict, cfg: dict[str, Any], *, analyses: Sequence[str], programs: Sequence[str],
                   pairing: dict[str, bool], n_bootstrap: int | None, out: Collected,
                   log: Callable[[str], None] = print) -> None:
    """Full pipeline for ONE cohort (never pooled). Appends everything to ``out``."""
    inf_cfg = cfg["informativeness"]
    alphas, cvs, mincov = cfg["probe"]["alphas"], int(cfg["probe"]["cv_splits"]), float(cfg["programs"]["min_signature_coverage"])
    patients = sub.patient_id.to_numpy().astype(str)
    masks = _split_masks(sub)
    nb = n_bootstrap or int(cfg["bootstrap"]["n_bootstrap"])

    # ---- primary split fit (always needed: informativeness is defined on the Full train side)
    t0 = time.time()
    need_reps = REPS if PRIMARY_ANALYSIS in analyses else ("full",)
    eval_masks = {"validation": masks["validation"], "test": masks["test"]} if PRIMARY_ANALYSIS in analyses else {}
    prim = run_split(X, expr, genes, signatures, programs, patients, masks["train"], eval_masks, alphas=alphas,
                     cv_splits=cvs, min_coverage=mincov, reps=need_reps)
    log(f"[{key}] primary split fit done in {time.time() - t0:.0f}s (programs: {prim.scorer.names})")
    st = prim.scorer.status
    for p in programs:
        if not st[p]["included"]:
            out.exclusions.append(dict(cohort=key, level="tile", program=p, informativeness_class="excluded",
                                       status="excluded_insufficient_coverage",
                                       reason=f"usable/declared={st[p]['coverage']:.3f} < {mincov} (train std>1e-12)",
                                       full_metric_used="", full_metric_value=np.nan, ci_low=np.nan,
                                       threshold=mincov, rule="ensembl_gmt_coverage"))
    out.spatial_audit += spatial_audit_rows(key, sub, {p: st[p]["included"] for p in programs}, 0, 0)
    train_p = sorted(set(patients[masks["train"]]))
    test_p = sorted(set(patients[masks["test"]]))
    val_p = sorted(set(patients[masks["validation"]]))

    # ---- informativeness: Full only, train-side OOF
    info: dict[str, dict] = {}
    for j, p in enumerate(prim.scorer.names):
        fit = prim.fits[(p, "full")]
        ci = bootstrap_cv_pearson_ci(fit.oof_prediction, prim.y_train[:, j], prim.train_groups,
                                     n_bootstrap=int(inf_cfg["n_bootstrap"]), seed=int(inf_cfg["seed"]))
        info[p] = classify_program_informativeness(fit.cv_pearson, full_train_side_ci_low=ci["low"],
                                                   min_cv_pearson=float(inf_cfg["min_cv_pearson"]),
                                                   min_ci_low=float(inf_cfg["min_ci_low"]))
        info[p]["ci_high"] = ci["high"]
        if info[p]["label"] == WEAK:
            out.exclusions.append(dict(
                cohort=key, level="tile", program=p, informativeness_class=WEAK, status="weak_signal",
                reason="; ".join(info[p]["reasons"]),
                full_metric_used=(f"Full train-side patient-grouped CV Pearson={fit.cv_pearson:.3f} "
                                  f"(95% CI low {ci['low']:.3f})"),
                full_metric_value=fit.cv_pearson, ci_low=ci["low"], threshold=float(inf_cfg["min_cv_pearson"]),
                rule=f"informative iff cv_pearson>={inf_cfg['min_cv_pearson']} and ci_low>{inf_cfg['min_ci_low']}; "
                     "Full only, train side"))
    for p in programs:
        s = st[p]
        i = info.get(p)
        out.program_summary.append(dict(
            cohort=key, level="tile", program=p, n_genes_declared=s["n_declared"], n_genes_present=s["n_present"],
            n_genes_usable=s["n_usable"], coverage=s["coverage"], included=s["included"],
            informativeness=(i["label"] if i else "excluded"),
            informativeness_rule="full_only_train_side_cv",
            full_train_cv_pearson=(i["pearson"] if i else np.nan), full_train_cv_ci_low=(i["ci_low"] if i else np.nan),
            full_train_cv_ci_high=(i["ci_high"] if i else np.nan), n_train_patients=len(train_p),
            n_validation_patients=len(val_p), n_test_patients=len(test_p),
            alpha_full_primary=(prim.fits[(p, "full")].alpha if i else np.nan),
            alpha_eaf_primary=(prim.fits[(p, "eaf")].alpha if (i and PRIMARY_ANALYSIS in analyses) else np.nan)))

    def emit_alphas(analysis, fold, o: SplitOutput):
        for (p, rep), f in o.fits.items():
            out.probe_alphas.append(dict(cohort=key, analysis=analysis, fold=fold, program=p, representation=rep,
                                         alpha=f.alpha, cv_pearson_train=f.cv_pearson, n_cv_splits=f.n_splits,
                                         n_train_spots=o.audit["n_train_spots"],
                                         n_train_patients=o.audit["n_train_patients"]))

    # ---- primary analysis
    if PRIMARY_ANALYSIS in analyses:
        sp_test = sub[masks["test"]].reset_index(drop=True)
        sp_val = sub[masks["validation"]].reset_index(drop=True)
        emit_alphas(PRIMARY_ANALYSIS, "primary", prim)
        out.split_audit.append(_audit_row(key, PRIMARY_ANALYSIS, "primary", train_p, test_p, val_p, pairing, prim, True))
        for j, p in enumerate(prim.scorer.names):
            thr = prim.thresholds[p]
            yt = prim.y_eval["test"][:, j]
            res = evaluate_paired(sp_test, yt, prim.preds[(p, "full")]["test"], prim.preds[(p, "eaf")]["test"],
                                  np.full(len(yt), thr), cfg, nb)
            pr, tk = paired_rows(res, cohort=key, analysis=PRIMARY_ANALYSIS, program=p,
                                 informativeness=info[p]["label"], cfg=cfg)
            out.paired += pr
            out.tasks += tk
            out.n_cohort_program_analyses += 1
            for rep in REPS:
                out.predictions.append(_pred_frame(sp_test, key, PRIMARY_ANALYSIS, "primary", p, rep, yt,
                                                   prim.preds[(p, rep)]["test"]))
                yv = prim.y_eval["validation"][:, j]
                vm = patient_mean_metrics(sp_val, yv, prim.preds[(p, rep)]["validation"], thr)
                for m, v in vm.items():
                    out.validation.append(dict(cohort=key, program=p, representation=rep, metric=m, value=v,
                                               n_patients=len(val_p), n_slides=sp_val.slide_id.nunique(),
                                               n_spots=len(sp_val),
                                               note="reporting sanity only; never used for selection"))
            log(f"[{key}] primary/{p}: {len(test_p)} test patients, {res['n_distinct_patient_resamples']} "
                f"distinct resamples; label={info[p]['label']}")
        # qualitative example: pre-registered lower-median test slide by spot count
        counts = sp_test.groupby("slide_id").size().reset_index(name="n").sort_values(["n", "slide_id"], kind="stable")
        if len(counts):
            slide = counts.slide_id.iloc[(len(counts) - 1) // 2]
            sel = (sp_test.slide_id == slide).to_numpy()
            for j, p in enumerate(prim.scorer.names):
                out.qualitative.append(pd.DataFrame(dict(
                    cohort=key, slide_id=slide, program=p, x=sp_test.x.to_numpy(float)[sel],
                    y=sp_test.y.to_numpy(float)[sel], y_true=prim.y_eval["test"][sel, j],
                    pred_full=prim.preds[(p, "full")]["test"][sel], pred_eaf=prim.preds[(p, "eaf")]["test"][sel])))

    # ---- secondary: patient-rotation CV
    if CV_ANALYSIS in analyses:
        acfg = cfg["analyses"][CV_ANALYSIS]
        folds = patient_cv_folds(patients, int(acfg["n_folds"]), int(acfg["fold_seed"]))
        n = len(sub)
        oof = {r: np.full((n, len(programs)), np.nan) for r in REPS}
        ytrue = np.full((n, len(programs)), np.nan)
        thr_row = np.full((n, len(programs)), np.nan)
        prog_ok = {p: True for p in programs}
        fold_of = np.full(n, -1)
        for f, (tr_p, te_p) in enumerate(folds):
            tm = np.isin(patients, tr_p)
            em = np.isin(patients, te_p)
            fold_of[em] = f
            o = run_split(X, expr, genes, signatures, programs, patients, tm, {"test": em}, alphas=alphas,
                          cv_splits=cvs, min_coverage=mincov)
            emit_alphas(CV_ANALYSIS, f, o)
            out.split_audit.append(_audit_row(key, CV_ANALYSIS, f, tr_p, te_p, [], pairing, o, True))
            for p in programs:
                if p not in o.scorer.names:
                    prog_ok[p] = False
                    continue
                j, jj = programs.index(p), o.scorer.names.index(p)
                ytrue[em, j] = o.y_eval["test"][:, jj]
                thr_row[em, j] = o.thresholds[p]
                for r in REPS:
                    oof[r][em, j] = o.preds[(p, r)]["test"]
            log(f"[{key}] cv fold {f}: train {len(tr_p)} / test {len(te_p)} patients")
        if (fold_of < 0).any():
            raise ProtocolError("some spots were never in a CV test fold")
        for j, p in enumerate(programs):
            if p not in info:
                continue
            if not prog_ok[p]:
                out.exclusions.append(dict(cohort=key, level="tile", program=p, informativeness_class="excluded",
                                           status="excluded_cv_insufficient_coverage",
                                           reason="program below coverage in at least one CV fold's train part",
                                           full_metric_used="", full_metric_value=np.nan, ci_low=np.nan,
                                           threshold=mincov, rule="ensembl_gmt_coverage_per_fold"))
                continue
            res = evaluate_paired(sub, ytrue[:, j], oof["full"][:, j], oof["eaf"][:, j], thr_row[:, j], cfg, nb)
            pr, tk = paired_rows(res, cohort=key, analysis=CV_ANALYSIS, program=p,
                                 informativeness=info[p]["label"], cfg=cfg)
            out.paired += pr
            out.tasks += tk
            out.n_cohort_program_analyses += 1
            for r in REPS:
                out.predictions.append(_pred_frame(sub, key, CV_ANALYSIS, fold_of, p, r, ytrue[:, j], oof[r][:, j]))
            log(f"[{key}] cv/{p}: {res['n_patients']} patients")


# ------------------------------------------------------------------ provenance
def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def collect_provenance(cfg: dict[str, Any], paths: dict[str, Path], self_check: dict[str, Any]) -> dict[str, Any]:
    import scipy
    import sklearn
    prov_json = {}
    try:
        prov_json = json.loads(Path(paths["eaf_export_provenance"]).read_text())
    except Exception:  # noqa: BLE001
        pass
    ckpt = prov_json.get("checkpoint")
    ckpt_sha = None
    if ckpt and Path(ckpt).is_file():
        ckpt_sha = sha256(ckpt)
    return dict(
        protocol_id=cfg["protocol"]["id"], created_utc=utc_stamp(), git_sha=_git("rev-parse", "HEAD"),
        git_dirty_files=len([x for x in _git("status", "--porcelain").splitlines() if x.strip()]),
        config_path=cfg["_path"], config_sha256=cfg["_sha256"],
        files={k: dict(path=str(v), sha256=sha256(v)) for k, v in paths.items() if Path(v).is_file()},
        tile_eaf_checkpoint=dict(path=ckpt, sha256_actual=ckpt_sha,
                                 sha256_recorded_by_export=prov_json.get("checkpoint_sha256"),
                                 matches_export_record=(ckpt_sha == prov_json.get("checkpoint_sha256")
                                                        if ckpt_sha else None)),
        libraries=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                       scipy=scipy.__version__, sklearn=sklearn.__version__),
        metrics_self_check=self_check)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def write_json(path: Path, obj: Any) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, default=_json_default) + "\n")


# ------------------------------------------------------------------ data loading shared by run + dry-run
@dataclass
class LoadedData:
    spots: pd.DataFrame
    patient_to_split: dict[str, str]
    signatures: dict[str, dict]
    programs: list[str]
    genes: list[str]
    expr: np.ndarray                      # (n_spots_in_spots_csv_order, n_genes) log1p CP10k
    Xfull: np.ndarray | None
    Xeaf: np.ndarray | None
    pairing: dict[str, bool] | None
    paths: dict[str, Path]
    timings: dict[str, float]


def load_inputs(cfg: dict[str, Any], programs: Sequence[str] | None = None, *, need_embeddings: bool = True,
                log: Callable[[str], None] = print) -> LoadedData:
    paths = {k: expand_env(v) for k, v in cfg["inputs"].items()}
    t = {}
    t0 = time.time()
    spots = read_spots(paths["spots"])
    p2s = load_split_json(paths["split"])
    signatures = read_signatures(paths["gmt"])
    programs = list(programs or cfg["programs"]["names"])
    unknown = [p for p in programs if p not in signatures]
    if unknown:
        raise ProtocolError(f"programs not in GMT: {unknown}")
    t["spots_split_gmt_s"] = time.time() - t0
    Xf = Xe = pairing = None
    if need_embeddings:
        t0 = time.time()
        Xf, idf = load_embeddings(paths["full_embeddings"], spots.spot_id)
        Xe, ide = load_embeddings(paths["eaf_embeddings"], spots.spot_id)
        pairing = check_pairing(idf, ide, spots)
        t["embeddings_s"] = time.time() - t0
    t0 = time.time()
    wanted = sorted({g for p in programs for g in signatures[p]["genes"]})
    log(f"streaming expression for {len(wanted)} declared program genes ...")
    ex = read_expression_subset(paths["expression"], wanted)
    order = {sid: i for i, sid in enumerate(ex["spot_id"])}
    if set(spots.spot_id) != set(order):
        raise ProtocolError("expression spot ids do not equal spots.csv ids")
    idx = np.array([order[s] for s in spots.spot_id])
    expr = log1p_cp10k(ex["counts"][idx], ex["totals"][idx])
    t["expression_stream_s"] = time.time() - t0
    return LoadedData(spots, p2s, signatures, programs, list(ex["genes"]), expr, Xf, Xe, pairing, paths, t)


def cohort_keys(cfg: dict[str, Any], selected: Sequence[str] | None) -> list[str]:
    keys = list(cfg["cohorts"])
    sel = list(selected) if selected else keys
    bad = [k for k in sel if k not in keys]
    if bad:
        raise ProtocolError(f"unknown cohorts {bad}; known {keys}")
    return sel


def dry_run_plan(cfg: dict[str, Any], data: LoadedData, cohorts: Sequence[str], analyses: Sequence[str]) -> dict[str, Any]:
    """Counts, program coverage and eligibility (train-only stats). No informativeness, no model fit."""
    plan: dict[str, Any] = dict(cohorts={})
    mincov = float(cfg["programs"]["min_signature_coverage"])
    for key in cohorts:
        spec = cfg["cohorts"][key]
        sub = cohort_view(data.spots, spec["spots_cohort"], data.patient_to_split)
        rows = sub["_row"].to_numpy()
        expr = data.expr[rows]
        masks = _split_masks(sub)
        scorer = fit_program_scorer(expr[masks["train"]], data.genes, data.signatures, data.programs, mincov)
        c = dict(role=spec["role"], splits={
            s: dict(n_patients=int(sub.patient_id[m].nunique()), n_slides=int(sub.slide_id[m].nunique()),
                    n_spots=int(m.sum())) for s, m in masks.items()},
            programs=scorer.status, analyses={})
        c["splits"]["ALL"] = dict(n_patients=int(sub.patient_id.nunique()), n_slides=int(sub.slide_id.nunique()),
                                  n_spots=len(sub))
        if PRIMARY_ANALYSIS in analyses:
            c["analyses"][PRIMARY_ANALYSIS] = dict(train=c["splits"]["train"], validation_reporting_only=c["splits"]["validation"],
                                                   test=c["splits"]["test"])
        if CV_ANALYSIS in analyses:
            a = cfg["analyses"][CV_ANALYSIS]
            folds = patient_cv_folds(sub.patient_id, int(a["n_folds"]), int(a["fold_seed"]))
            c["analyses"][CV_ANALYSIS] = dict(n_folds=len(folds), test_patients_per_fold=[len(t) for _, t in folds],
                                              train_patients_per_fold=[len(tr) for tr, _ in folds],
                                              n_patients=int(sub.patient_id.nunique()))
        plan["cohorts"][key] = c
    return plan


# ------------------------------------------------------------------ full run
LEVEL_ROWS = [
    dict(level="tile", status="defined", reason="Full CONCH v1.5 vs Tile-EAF src02_keep15 spot embeddings keyed by spot_id"),
    dict(level="wsi_spot_resolved", status="not_defined",
         reason=("TITAN / WSI-EAF (src01_keep15) export ONE pooled embedding per slide; no per-spot or per-region "
                 "representation is defined and no caches exist for these slides. Not fabricated.")),
]


def _df(rows: list[dict], cols: list[str] | None = None) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    return df[cols] if cols is not None and len(df) else df


PAIRED_COLS = ["program", "level", "metric", "metric_tier", "mean_full", "mean_eaf", "delta_mean", "delta_direction",
               "delta_favours_eaf", "ci_low", "ci_high", "n_patients", "n_slides", "n_spots", "n_bootstrap_valid",
               "n_bootstrap_invalid", "invalid_reasons", "informativeness", "cohort", "analysis", "n_patients_valid",
               "status", "n_distinct_patient_resamples", "ci_reliability", "slide_nan_reasons"]
SPLIT_AUDIT_FLAGS = ["full_eaf_same_spots", "full_eaf_same_patients", "scaler_fit_on_train_only",
                     "alpha_selected_on_train_only", "program_stats_fit_on_train_only", "no_random_spot_split"]


def split_audit_ok(rows: list[dict]) -> bool:
    return bool(rows) and all(r["patient_overlap"] == 0 and all(r[f] is True or r[f] == True for f in SPLIT_AUDIT_FLAGS)  # noqa: E712
                              for r in rows)


def run_protocol(cfg: dict[str, Any], out_dir: Path, *, cohorts: Sequence[str] | None = None,
                 analyses: Sequence[str] | None = None, programs: Sequence[str] | None = None,
                 n_bootstrap: int | None = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Run the whole frozen protocol, write every artefact except the RUN_* markers, return the summary."""
    out_dir = Path(out_dir)
    t_all = time.time()
    cohorts = cohort_keys(cfg, cohorts)
    analyses = list(analyses or cfg["analyses"]["names"])
    bad = [a for a in analyses if a not in ANALYSES]
    if bad:
        raise ProtocolError(f"unknown analyses {bad}")
    self_check = metrics_self_check()
    log(f"metrics self-check passed={self_check['passed']}")
    data = load_inputs(cfg, programs, log=log)
    log(f"loaded inputs: {data.timings}")
    col = Collected()
    for key in cohorts:
        sub = cohort_view(data.spots, cfg["cohorts"][key]["spots_cohort"], data.patient_to_split)
        rows = sub["_row"].to_numpy()
        X = {"full": data.Xfull[rows], "eaf": data.Xeaf[rows]}
        analyse_cohort(key, sub, X, data.expr[rows], data.genes, data.signatures, cfg, analyses=analyses,
                       programs=data.programs, pairing=data.pairing, n_bootstrap=n_bootstrap, out=col, log=log)
        del X
    paired = _df(col.paired)
    if paired.empty:
        raise ProtocolError("no paired results were produced")
    # ---- exclusions / notes
    ex = list(col.exclusions)
    ex.append(dict(cohort="all", level="wsi_spot_resolved", program="all", informativeness_class="not_defined",
                   status="not_defined", reason=LEVEL_ROWS[1]["reason"], full_metric_used="", full_metric_value=np.nan,
                   ci_low=np.nan, threshold=np.nan, rule="frozen protocol (1)"))
    ex.append(dict(cohort="breast|kidney", level="tile", program="all", informativeness_class="note", status="note",
                   reason=("cohort is perfectly confounded with organ/platform/resolution (breast ST 20x vs kidney RCC "
                           "Visium 40x); cohorts are analysed separately and never pooled; breast is primary"),
                   full_metric_used="", full_metric_value=np.nan, ci_low=np.nan, threshold=np.nan, rule="frozen protocol (2)"))
    for key in cohorts:
        s = next(r for r in col.spatial_audit if r["cohort"] == key and r["split"] == "test")
        if s["n_patients"] < int(cfg["bootstrap"]["min_patients_reliable_ci"]):
            ex.append(dict(cohort=key, level="tile", program="all", informativeness_class="note", status="note",
                           reason=(f"primary test split has only {s['n_patients']} patients: patient-bootstrap CIs are "
                                   "wide/unstable (few distinct resamples); see n_distinct_patient_resamples"),
                           full_metric_used="", full_metric_value=np.nan, ci_low=np.nan, threshold=np.nan,
                           rule="frozen protocol (5)"))
    ex.append(dict(cohort="all", level="tile", program="all", informativeness_class="note", status="note",
                   reason="symbol GMT scores zero programs (coverage 0.35/0.46 < 0.8); Ensembl GMT used (data-driven correction)",
                   full_metric_used="", full_metric_value=np.nan, ci_low=np.nan, threshold=np.nan, rule="frozen protocol (3)"))
    # ---- write
    paired[[c for c in PAIRED_COLS if c in paired]].to_csv(out_dir / "paired_deltas.csv", index=False)
    _df(col.tasks).to_csv(out_dir / "task_results.csv", index=False)
    _df(col.spatial_audit).to_csv(out_dir / "spatial_audit.csv", index=False)
    _df(col.program_summary).to_csv(out_dir / "program_summary.csv", index=False)
    _df(ex).to_csv(out_dir / "exclusions_or_weak_signal.csv", index=False)
    _df(col.split_audit).to_csv(out_dir / "split_audit.csv", index=False)
    _df(col.probe_alphas).to_csv(out_dir / "probe_alphas.csv", index=False)
    _df(col.validation).to_csv(out_dir / "validation_sanity.csv", index=False)
    _df(LEVEL_ROWS).to_csv(out_dir / "level_status.csv", index=False)
    pd.concat(col.predictions, ignore_index=True).to_csv(out_dir / "predictions.csv", index=False, float_format="%.6g")
    if col.qualitative:
        pd.concat(col.qualitative, ignore_index=True).to_csv(out_dir / "qualitative_examples.csv", index=False)
    prov = collect_provenance(cfg, data.paths, self_check)
    prov["timings_s"] = {**data.timings, "total_s": time.time() - t_all}
    prov["cohorts"] = list(cohorts)
    prov["analyses"] = list(analyses)
    prov["n_bootstrap"] = int(n_bootstrap or cfg["bootstrap"]["n_bootstrap"])
    write_json(out_dir / "run_provenance.json", prov)
    weak = sorted({f"{r['cohort']}:{r['program']}" for r in col.program_summary if r["informativeness"] == WEAK})
    leak_ok = split_audit_ok(col.split_audit)
    pairing_ok = bool(data.pairing and all(data.pairing.values()) and all(r["patient_overlap"] == 0 for r in col.split_audit))
    audit_ok = bool(pairing_ok and all(r["coordinates_available"] for r in col.spatial_audit))
    return dict(audit_ok=audit_ok, patient_pairing_ok=pairing_ok, leakage_audit_ok=leak_ok,
                metrics_validated=bool(self_check["passed"]), n_cohort_program_analyses=col.n_cohort_program_analyses,
                representation=cfg["protocol"]["representation"], level="tile",
                primary_cohort=cfg["protocol"]["primary_cohort"], weak_signal_programs=weak)
