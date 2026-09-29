"""Frozen `tcga_survival_v1` protocol: Full vs EAF, patient-level survival.

This module holds the protocol logic (config, patient/endpoint preparation,
paired cross-validation, shared-draw paired bootstrap). The public metric
functions live in ``tcga_survival`` and are reused UNCHANGED. The CLI is
``scripts/evaluation/evaluate_tcga_survival.py``.

Conventions (all fixed by ``configs/registry/tcga_survival.toml``, before any
metric is computed; no rule depends on performance):

* patient = first 12 barcode characters; tumour slides only (sample type 01-09);
  patients with several WSI: MEAN of the slide embeddings over the slides that
  exist (complete) in BOTH caches (same slide list for Full and EAF; never
  chosen by label/outcome);
* only patients with a valid endpoint (time > 0, event in {0, 1}) present in
  both representations; eligibility by number of events;
* stratified-by-event 5-fold CV per seed, IDENTICAL folds for Full and EAF
  (asserted); standardisation and inner-CV alpha selection use the TRAIN fold
  only;
* Uno C: censoring KM estimated on the TRAIN fold; tau = ``tau_quantile`` of the
  TRAIN follow-up, truncated where the train censoring survival falls below
  ``g_floor``; IBS: grid from TRAIN event times to tau_eff, Breslow baseline of
  the train fold, same train IPCW;
* pooled out-of-fold value (per seed) = metric of the pooled predictions where
  each patient's risk is its within-fold rank in [0, 1] (raw linear predictors
  of different fold models are not on a common scale); the IPCW weights /
  Brier terms of each patient come from the censoring model of ITS train fold;
* paired bootstrap: ONE patient resample per replicate shared by both
  representations and all seeds; the censoring model / tau are held FIXED per
  fold (from the train fold attached to each prediction) and are NOT
  re-estimated on the resample; the replicate's delta is the mean over seeds of
  the per-seed pooled delta (seeds are repeats, not independent samples).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from src.wsi_pipeline import tcga_survival as ts
from src.wsi_pipeline.repeated_cv_bootstrap import draw_patient_weights

CRC_LABEL = "CRC(COAD+READ)"
CRC_MEMBERS = ("COAD", "READ")
REPS = ("full", "eaf")                       # generic keys; display names in config
METRICS = ("uno_c", "harrell_c", "ibs")
METRIC_TIER = {"uno_c": "primary", "harrell_c": "secondary", "ibs": "secondary"}
METRIC_DIRECTION = {"uno_c": "higher_is_better", "harrell_c": "higher_is_better", "ibs": "lower_is_better"}
CLINICAL_SHA_KEYS = ("sha256", "clinical_sha256", "csv_sha256", "file_sha256", "tcga_cdr_survival_csv_sha256")


class SurvivalProtocolError(ValueError):
    pass


class PatientLeakageError(SurvivalProtocolError):
    pass


class PairingError(SurvivalProtocolError):
    pass


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
def _mini_toml(text: str) -> dict:
    """Fallback for python<3.11 without tomli: flat sections, JSON-compatible values."""
    out: dict[str, Any] = {}
    cur = out
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            cur = out.setdefault(line[1:-1].strip(), {})
            continue
        key, _, val = line.partition("=")
        val = val.strip()
        try:
            parsed = json.loads(val)
        except json.JSONDecodeError:
            parsed = val
        cur[key.strip()] = parsed
    return out


def load_toml(path: Path) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    try:
        try:
            import tomllib
        except ModuleNotFoundError:  # py<3.11
            import tomli as tomllib  # type: ignore
        return tomllib.loads(text)
    except ModuleNotFoundError:
        return _mini_toml(text)


@dataclass(frozen=True)
class SurvivalConfig:
    benchmark_id: str
    cache_key: str
    clinical_relpath: str
    provenance_name: str
    baseline_name: str
    baseline_subdir: str
    eaf_name: str
    eaf_subdir: str
    cohorts: tuple[str, ...]
    include_crc: bool
    endpoints: tuple[str, ...]
    endpoint_tier: Mapping[str, str]
    min_events_excluded: int
    min_events_primary: int
    n_folds: int
    seeds: tuple[int, ...]
    min_train_events: int
    min_test_events: int
    min_usable_folds_per_seed: int
    n_bootstrap: int
    bootstrap_seed: int
    ci_level: float
    alpha_grid: tuple[float, ...]
    inner_folds: int
    cox_max_iter: int
    tau_quantile: float
    g_floor: float
    ibs_n_points: int
    ibs_lo_quantile: float
    ibs_min_test_events_in_window: int

    def replace(self, **kw) -> "SurvivalConfig":
        from dataclasses import replace

        return replace(self, **kw)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "registry" / "tcga_survival.toml"


def load_survival_config(path: Path | None = None) -> SurvivalConfig:
    d = load_toml(Path(path) if path else DEFAULT_CONFIG_PATH)
    b, r, c, e, el, cv, bs, cx, m = (d[k] for k in ("benchmark", "representations", "cohorts", "endpoints", "eligibility", "cv", "bootstrap", "cox", "metrics"))
    return SurvivalConfig(
        benchmark_id=b["benchmark_id"], cache_key=b["cache_key"], clinical_relpath=b["clinical_relpath"], provenance_name=b["provenance_name"],
        baseline_name=r["baseline_name"], baseline_subdir=r["baseline_subdir"], eaf_name=r["eaf_name"], eaf_subdir=r["eaf_subdir"],
        cohorts=tuple(c["separate"]), include_crc=bool(c["include_crc"]),
        endpoints=tuple(e["list"]), endpoint_tier={ep: e[f"tier_{ep}"] for ep in e["list"]},
        min_events_excluded=int(el["min_events_excluded"]), min_events_primary=int(el["min_events_primary"]),
        n_folds=int(cv["n_folds"]), seeds=tuple(int(s) for s in cv["seeds"]), min_train_events=int(cv["min_train_events"]),
        min_test_events=int(cv["min_test_events"]), min_usable_folds_per_seed=int(cv["min_usable_folds_per_seed"]),
        n_bootstrap=int(bs["n_bootstrap"]), bootstrap_seed=int(bs["seed"]), ci_level=float(bs["ci_level"]),
        alpha_grid=tuple(float(a) for a in cx["alpha_grid"]), inner_folds=int(cx["inner_folds"]), cox_max_iter=int(cx["max_iter"]),
        tau_quantile=float(m["tau_quantile"]), g_floor=float(m["g_floor"]), ibs_n_points=int(m["ibs_n_points"]),
        ibs_lo_quantile=float(m["ibs_lo_quantile"]), ibs_min_test_events_in_window=int(m["ibs_min_test_events_in_window"]),
    )


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_sha(repo_root: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


# --------------------------------------------------------------------------
# Provenance / validation flags
# --------------------------------------------------------------------------
def check_clinical_provenance(clinical_path: Path, provenance_name: str) -> tuple[bool, dict]:
    """True only if ``provenance_name`` exists next to the clinical file and its
    recorded sha256 equals the sha256 of the clinical file."""
    clinical_path = Path(clinical_path)
    prov = clinical_path.parent / provenance_name
    info: dict[str, Any] = {"provenance_file": str(prov), "clinical_file": str(clinical_path)}
    if not clinical_path.is_file():
        info["reason"] = "clinical file missing"
        return False, info
    actual = file_sha256(clinical_path)
    info["clinical_sha256"] = actual
    if not prov.is_file():
        info["reason"] = "provenance file missing"
        return False, info
    try:
        data = json.loads(prov.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        info["reason"] = f"provenance unreadable: {exc}"
        return False, info
    info["provenance"] = data
    recorded = next((data[k] for k in CLINICAL_SHA_KEYS if isinstance(data, dict) and isinstance(data.get(k), str)), None)
    if recorded is None:
        info["reason"] = f"no sha256 key ({CLINICAL_SHA_KEYS}) in provenance"
        return False, info
    info["recorded_sha256"] = recorded
    if recorded.lower() != actual:
        info["reason"] = "sha256 mismatch"
        return False, info
    return True, info


def read_metrics_validation(path: Path | None) -> tuple[bool, dict]:
    """``survival_metrics_validated`` is True only if the report exists and its
    ``all_within_tolerance`` is literally ``true``. Never assumed."""
    if path is None:
        return False, {"reason": "no --metrics-validated-report given"}
    p = Path(path)
    if not p.is_file():
        return False, {"reason": f"report not found: {p}"}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return False, {"reason": f"unreadable: {exc}"}
    ok = isinstance(data, dict) and data.get("all_within_tolerance") is True
    return bool(ok), {"report": str(p), "sha256": file_sha256(p), "all_within_tolerance": data.get("all_within_tolerance") if isinstance(data, dict) else None}


# --------------------------------------------------------------------------
# Metrics backend
# --------------------------------------------------------------------------
class MetricsBackend:
    """Per-fold Harrell / Uno C. ``sksurv`` when importable (or requested),
    otherwise the repo NumPy implementation. The pooled out-of-fold values and
    the shared bootstrap ALWAYS use the repo NumPy implementation (fixed
    per-fold IPCW), which the sksurv reference tests validate; when the sksurv
    backend is active every per-fold value is cross-checked against NumPy and
    the maximum absolute difference is recorded."""

    def __init__(self, name: str = "numpy", version: str | None = None):
        self.name, self.version = name, version
        self.max_abs_diff = 0.0
        self.n_checked = 0
        self.fallbacks: list[str] = []

    @property
    def label(self) -> str:
        return f"sksurv {self.version}" if self.name == "sksurv" else "numpy"

    def per_fold(self, ttr, etr, tte, ete, risk, tau_q: float, g_floor: float) -> tuple[float, float]:
        h_np, _ = ts.harrell_cindex(tte, ete, risk)
        u_np, _, tau_eff = ts.uno_cindex(ttr, etr, tte, ete, risk, tau_q, g_floor)
        if self.name != "sksurv":
            return h_np, u_np
        try:
            from sksurv.metrics import concordance_index_censored, concordance_index_ipcw
            from sksurv.util import Surv

            h = float(concordance_index_censored(np.asarray(ete).astype(bool), np.asarray(tte, float), risk)[0])
            u = float(concordance_index_ipcw(Surv.from_arrays(np.asarray(etr).astype(bool), np.asarray(ttr, float)),
                                             Surv.from_arrays(np.asarray(ete).astype(bool), np.asarray(tte, float)),
                                             risk, tau=tau_eff)[0])
        except Exception as exc:  # noqa: BLE001  -- recorded, never hidden
            self.fallbacks.append(f"{type(exc).__name__}: {exc}")
            return h_np, u_np
        for a, b in ((h, h_np), (u, u_np)):
            if np.isfinite(a) and np.isfinite(b):
                self.max_abs_diff = max(self.max_abs_diff, abs(a - b))
        self.n_checked += 1
        return h, u


def resolve_backend(choice: str = "auto") -> MetricsBackend:
    if choice not in ("auto", "numpy", "sksurv"):
        raise ValueError(choice)
    if choice != "numpy":
        try:
            import sksurv  # type: ignore

            return MetricsBackend("sksurv", str(sksurv.__version__))
        except Exception:  # noqa: BLE001
            if choice == "sksurv":
                raise SurvivalProtocolError("--metrics-backend sksurv requested but scikit-survival is not importable")
    return MetricsBackend("numpy")


# --------------------------------------------------------------------------
# Clinical table / inventory / patient preparation
# --------------------------------------------------------------------------
def patient12(barcode: str) -> str:
    return str(barcode).strip()[:12]


def classify_event_eligibility(n_events: int, cfg: SurvivalConfig) -> str:
    if n_events < cfg.min_events_excluded:
        return "excluded"
    if n_events < cfg.min_events_primary:
        return "secondary_low_power"
    return "primary"


def cohort_members(label: str) -> tuple[str, ...]:
    label = label.removeprefix("TCGA-")
    if label in ("CRC", CRC_LABEL):
        return CRC_MEMBERS
    return (label,)


def cohort_label(label: str) -> str:
    label = label.removeprefix("TCGA-")
    return CRC_LABEL if label in ("CRC", CRC_LABEL) else label


def read_clinical(path: Path) -> tuple[list[dict], list[str]]:
    rows, fields = ts.read_clinical_table(Path(path))
    if "type" not in fields:
        raise SurvivalProtocolError(f"clinical file {path} has no 'type' column (TCGA-CDR format expected)")
    id_col = next((c for c in ts._PATIENT_COLUMNS if c in fields), None)
    if id_col is None:
        raise SurvivalProtocolError(f"clinical file {path} has no patient id column {ts._PATIENT_COLUMNS}")
    return rows, fields


def cohort_rows(rows: list[dict], fields: Sequence[str], members: Sequence[str]) -> list[dict]:
    id_col = next(c for c in ts._PATIENT_COLUMNS if c in fields)
    out = []
    for r in rows:
        if (r.get("type") or "").strip().removeprefix("TCGA-") in members:
            rr = dict(r)
            rr["_pid"] = patient12(r.get(id_col, ""))
            out.append(rr)
    return out


def _slide_complete(path: Path) -> bool:
    if path.suffix == ".npyd":
        try:
            meta = json.loads((path / "metadata.json").read_text())
            return bool(meta.get("complete")) and (path / "slide_embedding.npy").is_file()
        except Exception:  # noqa: BLE001
            return False
    return path.is_file()


def list_complete_tumour_slides(cohort_dir: Path) -> list[str]:
    """Complete (``.npyd`` preferred, ``.h5`` fallback) TUMOUR slide ids in a cohort cache dir."""
    cohort_dir = Path(cohort_dir)
    if not cohort_dir.is_dir():
        return []
    found: dict[str, bool] = {}
    for p in cohort_dir.iterdir():
        if not p.name.startswith("TCGA-"):
            continue
        for suf in (".npyd", ".h5"):
            if p.name.endswith(suf):
                sid = p.name[: -len(suf)]
                found[sid] = found.get(sid, False) or _slide_complete(p)
    return sorted(s for s, ok in found.items() if ok and ts.is_tumour_slide(s))


@dataclass
class CohortInventory:
    label: str
    members: tuple[str, ...]
    dirs_full: dict[str, Path]
    dirs_eaf: dict[str, Path]
    slides_full: dict[str, list[tuple[str, str]]]     # patient -> [(member, slide)]
    slides_eaf: dict[str, list[tuple[str, str]]]
    common: dict[str, list[tuple[str, str]]]          # patient -> sorted slides present in BOTH
    n_slides_full_only: int = 0
    n_slides_eaf_only: int = 0


def build_inventory(label: str, cache_root: Path, cfg: SurvivalConfig) -> CohortInventory:
    members = cohort_members(label)
    dirs_f = {m: Path(cache_root) / cfg.baseline_subdir / f"TCGA-{m}" for m in members}
    dirs_e = {m: Path(cache_root) / cfg.eaf_subdir / f"TCGA-{m}" for m in members}
    sl_f = {m: set(list_complete_tumour_slides(dirs_f[m])) for m in members}
    sl_e = {m: set(list_complete_tumour_slides(dirs_e[m])) for m in members}
    by_f: dict[str, list] = {}
    by_e: dict[str, list] = {}
    common: dict[str, list] = {}
    for m in members:
        for s in sorted(sl_f[m]):
            by_f.setdefault(patient12(s), []).append((m, s))
        for s in sorted(sl_e[m]):
            by_e.setdefault(patient12(s), []).append((m, s))
        for s in sorted(sl_f[m] & sl_e[m]):
            common.setdefault(patient12(s), []).append((m, s))
    return CohortInventory(
        label=label, members=members, dirs_full=dirs_f, dirs_eaf=dirs_e, slides_full=by_f, slides_eaf=by_e, common=common,
        n_slides_full_only=sum(len(sl_f[m] - sl_e[m]) for m in members), n_slides_eaf_only=sum(len(sl_e[m] - sl_f[m]) for m in members),
    )


@dataclass
class EndpointData:
    cohort: str
    endpoint: str
    tier: str
    patient_ids: list[str]
    time: np.ndarray
    event: np.ndarray
    slides: dict[str, list[tuple[str, str]]]
    audit: dict
    eligibility: str
    reason: str

    @property
    def runnable(self) -> bool:
        return self.eligibility != "excluded"


def prepare_endpoint(label: str, endpoint: str, inv: CohortInventory, rows: list[dict], fields: Sequence[str], cfg: SurvivalConfig) -> EndpointData:
    """Audit row + eligibility for one cohort x endpoint (labels/slide inventory only; no features, no metric)."""
    members = cohort_members(label)
    crows = cohort_rows(rows, fields, members)
    cdr_pids = {r["_pid"] for r in crows if r["_pid"]}
    tier = cfg.endpoint_tier.get(endpoint, "supplementary")
    audit = {"cohort": label, "endpoint": endpoint, "endpoint_tier": tier, "n_patients_cdr": len(cdr_pids),
             "n_with_full": len(cdr_pids & set(inv.slides_full)), "n_with_eaf": len(cdr_pids & set(inv.slides_eaf)),
             "n_with_both": len(cdr_pids & set(inv.common)), "n_valid": 0, "n_events": 0, "event_rate": "", "median_followup": "",
             "n_patients_multi_wsi": 0, "eligibility": "excluded", "reason": ""}
    empty = EndpointData(label, endpoint, tier, [], np.array([]), np.array([], dtype=int), {}, audit, "excluded", "")

    def fail(reason: str) -> EndpointData:
        audit["reason"] = reason
        empty.reason = reason
        return empty

    tf, ef = ts._endpoint_columns(fields, endpoint)
    if tf is None or ef is None:
        return fail(f"endpoint_columns_missing: {endpoint}")
    clean = ts.clean_survival_table([r["_pid"] for r in crows], [r.get(tf) for r in crows], [r.get(ef) for r in crows])
    audit["n_dropped"] = json.dumps(clean.dropped, sort_keys=True)
    if not inv.common:
        return fail("cache_missing_or_no_common_slides: no tumour slide present in both representations")
    keep = [i for i, p in enumerate(clean.patient_ids) if p in inv.common]
    pids = [clean.patient_ids[i] for i in keep]
    t, e = clean.time[keep], clean.event[keep]
    audit["n_valid"] = len(pids)
    if not pids:
        return fail("no_valid_patients_with_both_representations")
    n_ev = int(e.sum())
    elig = classify_event_eligibility(n_ev, cfg)
    reason = f"events {n_ev} < {cfg.min_events_excluded}" if elig == "excluded" else ""
    audit.update(n_events=n_ev, event_rate=round(n_ev / len(pids), 6), median_followup=float(np.median(t)),
                 n_patients_multi_wsi=sum(1 for p in pids if len(inv.common[p]) > 1), eligibility=elig, reason=reason)
    return EndpointData(label, endpoint, tier, pids, t, e, {p: inv.common[p] for p in pids}, audit, elig, reason)


def build_features(data: EndpointData, inv: CohortInventory, load_embedding: Callable[[Path, str], np.ndarray | None]) -> tuple[np.ndarray, np.ndarray]:
    """Patient-mean-pooled slide embeddings for Full and EAF over the SAME slide list.
    A slide that cannot be loaded from either cache is a hard error (never silently one-sided)."""
    out = []
    for dirs in (inv.dirs_full, inv.dirs_eaf):
        sids, embs = [], []
        for pid in data.patient_ids:
            for member, sid in data.slides[pid]:
                v = load_embedding(dirs[member], sid)
                if v is None:
                    raise PairingError(f"{data.cohort}: embedding for {sid} unreadable in {dirs[member]}")
                sids.append(sid)
                embs.append(np.asarray(v, dtype=np.float32).reshape(-1))
        pid_order, X, _ = ts.aggregate_patient_embeddings(sids, np.stack(embs))
        if pid_order != data.patient_ids:
            raise PairingError(f"{data.cohort}: patient order mismatch after aggregation")
        out.append(X.astype(np.float64))
    assert_exact_pairing(data.patient_ids, data.patient_ids, out[0], out[1])
    return out[0], out[1]


def assert_exact_pairing(ids_full: Sequence[str], ids_eaf: Sequence[str], X_full=None, X_eaf=None) -> None:
    if list(ids_full) != list(ids_eaf):
        raise PairingError(f"Full and EAF patient lists differ ({len(ids_full)} vs {len(ids_eaf)}; symmetric difference {len(set(ids_full) ^ set(ids_eaf))})")
    if len(set(ids_full)) != len(list(ids_full)):
        raise PairingError("duplicate patient ids")
    for X in (X_full, X_eaf):
        if X is not None and np.asarray(X).shape[0] != len(ids_full):
            raise PairingError("feature matrix not aligned with patient ids")


# --------------------------------------------------------------------------
# Train-only fold statistics
# --------------------------------------------------------------------------
def ibs_grid_from_train(train_time, train_event, cfg: SurvivalConfig) -> tuple[np.ndarray | None, float, float, str]:
    """(grid, tau_eff, lo, reason). tau and the grid depend on TRAIN data only."""
    train_time = np.asarray(train_time, dtype=float)
    train_event = np.asarray(train_event).astype(bool)
    km = ts.km_censoring_distribution(train_time, train_event)
    tau_q = float(np.quantile(train_time, cfg.tau_quantile))
    tau_eff = ts.effective_tau(km, tau_q, cfg.g_floor)
    if train_event.sum() == 0:
        return None, tau_eff, float("nan"), "no_train_events"
    lo = float(np.quantile(train_time[train_event], cfg.ibs_lo_quantile))
    if not tau_eff > lo:
        return None, tau_eff, lo, "degenerate_censoring_train: tau_eff <= lowest IBS grid time"
    return np.linspace(lo, tau_eff, cfg.ibs_n_points), tau_eff, lo, ""


def fold_status(train_time, train_event, test_event, cfg: SurvivalConfig) -> tuple[str, str]:
    """('', '') if the fold is usable, else (machine_code, detail). Label/train-only except the test EVENT count."""
    n_tr, n_te = int(np.sum(train_event)), int(np.sum(test_event))
    if n_tr < cfg.min_train_events:
        return "train_events_below_min", f"{n_tr} < {cfg.min_train_events}"
    if n_te < cfg.min_test_events:
        return "test_events_below_min", f"{n_te} < {cfg.min_test_events}"
    grid, tau_eff, lo, why = ibs_grid_from_train(train_time, train_event, cfg)
    if grid is None:
        return "degenerate_censoring_train", why
    return "", ""


def brier_contributions(train_time, train_event, time, event, surv: np.ndarray, eval_times: np.ndarray) -> np.ndarray:
    """Per-patient IPCW Brier terms (n, K); their column means are exactly ``ts.brier_scores``."""
    time, event, _ = ts._validate(time, event)
    km = ts.km_censoring_distribution(*ts._validate(train_time, train_event)[:2])
    eval_times = np.asarray(eval_times, dtype=float)
    G_i = np.maximum(ts.eval_censoring_G(km, time), 1e-12)
    out = np.zeros((len(time), len(eval_times)))
    for k, t in enumerate(eval_times):
        G_t = max(float(ts.eval_censoring_G(km, t)), 1e-12)
        died = event & (time <= t)
        alive = time > t
        out[died, k] = surv[died, k] ** 2 / G_i[died]
        out[alive, k] = (1.0 - surv[alive, k]) ** 2 / G_t
    return out


def integrate_rows(terms: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Trapezoid rule over the grid, divided by the grid span (as ``ts.integrated_brier_score``)."""
    dt = np.diff(grid)
    return ((terms[:, 1:] + terms[:, :-1]) * 0.5 * dt[None, :]).sum(1) / (grid[-1] - grid[0])


def within_fold_rank(risk: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    return (rankdata(risk, method="average") - 1.0) / max(len(risk) - 1, 1)


@dataclass
class FoldFit:
    alpha: float
    converged: bool
    risk: np.ndarray
    surv_fn: Callable[[np.ndarray], np.ndarray]
    scaler_fit_on_train_only: bool
    alpha_selected_without_test: bool


def fit_fold(Xtr, ttr, etr, Xte, cfg: SurvivalConfig, *, inner_seed: int) -> FoldFit:
    """Fit on TRAIN only (standardisation, alpha selection); ``Xte`` is used solely to predict."""
    Xtr = np.asarray(Xtr, dtype=float)
    alpha, _ = ts.select_alpha_inner_cv(Xtr, ttr, etr, cfg.alpha_grid, seed=inner_seed, n_splits=cfg.inner_folds)
    model = ts.CoxRidge(alpha=alpha, max_iter=cfg.cox_max_iter).fit(Xtr, ttr, etr)
    scaler_ok = bool(np.allclose(model.mean_, Xtr.mean(0)))
    Xte = np.asarray(Xte, dtype=float)
    return FoldFit(alpha=float(alpha), converged=bool(model.converged_), risk=model.predict_risk(Xte),
                   surv_fn=lambda grid: model.predict_survival(Xte, grid), scaler_fit_on_train_only=scaler_ok,
                   alpha_selected_without_test=True)


# --------------------------------------------------------------------------
# Shared-draw paired bootstrap (pooled out-of-fold, fixed per-fold IPCW)
# --------------------------------------------------------------------------
@dataclass
class SeedOOF:
    seed: int
    covered: np.ndarray                    # bool (n,) patients predicted in a usable fold
    rank: dict[str, np.ndarray]            # rep -> within-fold rank (n,), nan if uncovered
    uno_w: np.ndarray                      # (n,) anchor IPCW weight from the patient's TRAIN-fold censoring model (0 if uncovered/outside tau)
    ibs_covered: np.ndarray                # bool (n,) patients in folds where IBS is computable
    ibs_contrib: dict[str, np.ndarray]     # rep -> (n,) integrated Brier contribution


def _conc(r: np.ndarray) -> np.ndarray:
    return ts._concordance_matrix(r)         # sksurv convention (C5): |diff| <= 1e-8 tied


def _quad(M: np.ndarray, A: np.ndarray) -> np.ndarray:
    return ((M @ A) * M).sum(1)


@dataclass
class PooledBootstrap:
    seeds: list[int]
    point: dict[str, dict[str, np.ndarray]]        # metric -> rep -> (S,) pooled value on the original data
    boot: dict[str, dict[str, np.ndarray]]         # metric -> rep -> (S, B), nan where invalid
    reasons: dict[str, np.ndarray]                 # metric -> (S, B) object; '' if valid


def pooled_paired_bootstrap(time, event, oofs: Sequence[SeedOOF], multiplicities: np.ndarray, *, chunk: int = 100,
                            reps: Sequence[str] = REPS) -> PooledBootstrap:
    """Pooled OOF Harrell / Uno / IBS per seed on the ORIGINAL data (row 0 of the
    computation, multiplicities = 1) and on every bootstrap replicate
    (``multiplicities[b]`` = patient counts of replicate b, SHARED by all seeds
    and representations)."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event).astype(bool)
    n = len(time)
    Mfull = np.vstack([np.ones((1, n)), np.asarray(multiplicities, dtype=float)])
    B1 = Mfull.shape[0]
    S = len(oofs)
    point = {m: {r: np.full(S, np.nan) for r in reps} for m in METRICS}
    boot = {m: {r: np.full((S, B1 - 1), np.nan) for r in reps} for m in METRICS}
    reasons = {m: np.full((S, B1 - 1), "", dtype=object) for m in METRICS}
    later = ts._later(time, event)          # sksurv convention (C1): tied event/censored pairs are comparable
    for s, oof in enumerate(oofs):
        cov = oof.covered.astype(float)
        Wh = (event[:, None] & later).astype(float) * cov[:, None] * cov[None, :]
        Wu = oof.uno_w[:, None] * later * cov[None, :]
        ev_cov = (event & oof.covered).astype(float)
        ibs_cov = oof.ibs_covered.astype(float)
        vals: dict[tuple[str, str], np.ndarray] = {}
        dens: dict[str, np.ndarray] = {}
        chunks = [(a, min(a + chunk, B1)) for a in range(0, B1, chunk)]
        for m in METRICS:
            for r in reps:
                vals[(m, r)] = np.full(B1, np.nan)
            dens[m] = np.zeros(B1)
        nev = np.zeros(B1)
        for a, b in chunks:
            M = Mfull[a:b]
            nev[a:b] = M @ ev_cov
            dens["harrell_c"][a:b] = _quad(M, Wh)
            dens["uno_c"][a:b] = _quad(M, Wu)
            dens["ibs"][a:b] = M @ ibs_cov
        for r in reps:
            rk = np.nan_to_num(oof.rank[r], nan=0.0)
            C = _conc(rk)
            for m, W in (("harrell_c", Wh), ("uno_c", Wu)):
                A = W * C
                for a, b in chunks:
                    num = _quad(Mfull[a:b], A)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        vals[(m, r)][a:b] = np.where(dens[m][a:b] > 0, num / dens[m][a:b], np.nan)
            del C
            c = np.nan_to_num(oof.ibs_contrib[r], nan=0.0) * ibs_cov
            with np.errstate(invalid="ignore", divide="ignore"):
                vals[("ibs", r)] = np.where(dens["ibs"] > 0, (Mfull @ c) / dens["ibs"], np.nan)
        for m in METRICS:
            for r in reps:
                point[m][r][s] = vals[(m, r)][0]
                boot[m][r][s] = vals[(m, r)][1:]
            why = np.full(B1, "", dtype=object)
            if m == "ibs":
                why[dens[m] <= 0] = "ibs_not_computable"
            else:
                why[dens[m] <= 0] = "no_comparable_pairs" if m == "harrell_c" else "no_ipcw_pairs_degenerate_censoring"
                why[nev <= 0] = "zero_events_in_resample"
            reasons[m][s] = why[1:]
    return PooledBootstrap([o.seed for o in oofs], point, boot, reasons)


def summarise_delta(pb: PooledBootstrap, metric: str, ci_level: float = 0.95, base: str = "full", other: str = "eaf") -> dict:
    """Delta = other - base. Replicate delta = mean over seeds; invalid if any seed is invalid."""
    d_seed = pb.boot[metric][other] - pb.boot[metric][base]          # (S, B)
    valid = np.all(np.isfinite(d_seed), axis=0)
    delta_b = d_seed.mean(0)[valid]
    n_b = d_seed.shape[1]
    reason_counter: Counter = Counter()
    for j in np.flatnonzero(~valid):
        col = pb.reasons[metric][:, j]
        first = next((x for x in col if x), "non_finite_value")
        reason_counter[first] += 1
    a = (1 - ci_level) / 2 * 100
    lo, hi = (float(np.percentile(delta_b, a)), float(np.percentile(delta_b, 100 - a))) if len(delta_b) else (float("nan"), float("nan"))
    pt = pb.point[metric]
    return {"mean_full": float(np.nanmean(pt[base])), "mean_eaf": float(np.nanmean(pt[other])),
            "delta_mean": float(np.nanmean(pt[other] - pt[base])), "ci_low": lo, "ci_high": hi,
            "n_bootstrap_valid": int(valid.sum()), "n_bootstrap_invalid": int(n_b - valid.sum()),
            "invalid_reasons": json.dumps(dict(reason_counter), sort_keys=True), "replicate_deltas": delta_b}


def delta_favours_eaf(metric: str, delta: float) -> bool:
    if not np.isfinite(delta):
        return False
    return bool(delta < 0) if METRIC_DIRECTION[metric] == "lower_is_better" else bool(delta > 0)


def bootstrap_rng(cfg: SurvivalConfig, cohort: str, endpoint: str) -> np.random.Generator:
    return np.random.default_rng([cfg.bootstrap_seed, zlib.crc32(f"{cohort}|{endpoint}".encode())])


# --------------------------------------------------------------------------
# Paired CV for one cohort x endpoint
# --------------------------------------------------------------------------
@dataclass
class PairedOutcome:
    cohort: str
    endpoint: str
    pids: list[str]
    predictions: list[dict] = field(default_factory=list)
    fold_metrics: list[dict] = field(default_factory=list)
    split_audit: list[dict] = field(default_factory=list)
    oofs: list[SeedOOF] = field(default_factory=list)
    seeds_used: list[int] = field(default_factory=list)
    seeds_skipped: dict[int, str] = field(default_factory=dict)
    fold_counts: dict[tuple[str, str], list[int]] = field(default_factory=dict)   # (rep, metric) -> [used, attempted]
    bootstrap: PooledBootstrap | None = None


def assert_no_overlap(train_ids, test_ids, where: str) -> int:
    n = len(set(train_ids) & set(test_ids))
    if n:
        raise PatientLeakageError(f"{where}: {n} patient(s) in both train and test")
    return n


def evaluate_paired_endpoint(cohort: str, endpoint: str, pids: Sequence[str], time, event, X_full, X_eaf, cfg: SurvivalConfig, *,
                             seeds: Sequence[int] | None = None, backend: MetricsBackend | None = None, n_bootstrap: int | None = None) -> PairedOutcome:
    backend = backend or MetricsBackend("numpy")
    seeds = list(seeds if seeds is not None else cfg.seeds)
    pids = list(pids)
    time = np.asarray(time, dtype=float)
    event = np.asarray(event).astype(int)
    assert_exact_pairing(pids, pids, X_full, X_eaf)
    Xs = {"full": np.asarray(X_full, dtype=float), "eaf": np.asarray(X_eaf, dtype=float)}
    names = {"full": cfg.baseline_name, "eaf": cfg.eaf_name}
    n = len(pids)
    P = np.asarray(pids, dtype=object)
    out = PairedOutcome(cohort, endpoint, pids)
    for rep in REPS:
        for m in METRICS:
            out.fold_counts[(rep, m)] = [0, 0]

    for seed in seeds:
        folds_by_rep = {rep: ts.make_patient_folds(pids, event, n_folds=cfg.n_folds, seed=seed) for rep in REPS}
        if not np.array_equal(folds_by_rep["full"], folds_by_rep["eaf"]):
            raise PairingError(f"{cohort} {endpoint} seed {seed}: Full and EAF folds differ")
        folds = folds_by_rep["full"]
        status = {}
        for k in range(cfg.n_folds):
            tr, te = folds != k, folds == k
            status[k] = fold_status(time[tr], event[tr], event[te], cfg)
        n_usable = sum(1 for v in status.values() if not v[0])
        seed_ok = n_usable >= cfg.min_usable_folds_per_seed
        if not seed_ok:
            out.seeds_skipped[seed] = f"seed_insufficient_usable_folds: {n_usable} < {cfg.min_usable_folds_per_seed}"
        oof = SeedOOF(seed, np.zeros(n, bool), {r: np.full(n, np.nan) for r in REPS}, np.zeros(n), np.zeros(n, bool),
                      {r: np.full(n, np.nan) for r in REPS})
        used: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {r: {} for r in REPS}
        flags: dict[int, dict] = {k: {"scaler": True, "alpha": True, "cens": True} for k in range(cfg.n_folds)}
        for k in range(cfg.n_folds):
            tr_ix, te_ix = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
            code, detail = status[k]
            if code or not seed_ok:
                continue
            ttr, etr, tte, ete = time[tr_ix], event[tr_ix], time[te_ix], event[te_ix]
            km = ts.km_censoring_distribution(ttr, etr.astype(bool))
            # censoring model fitted on the train fold only: every KM time is a train time
            flags[k]["cens"] = bool(set(km[0].tolist()) <= set(ttr.tolist()))
            tau_q = float(np.quantile(ttr, cfg.tau_quantile))
            tau_eff = ts.effective_tau(km, tau_q, cfg.g_floor)
            grid, _, lo, _ = ibs_grid_from_train(ttr, etr, cfg)
            n_win = int(np.count_nonzero(ete.astype(bool) & (tte >= grid[0]) & (tte <= grid[-1])))
            ibs_reason = "" if n_win >= cfg.ibs_min_test_events_in_window else f"ibs_test_events_in_window_below_min: {n_win} < {cfg.ibs_min_test_events_in_window}"
            oof.covered[te_ix] = True
            oof.uno_w[te_ix] = ts._uno_weights(tte, ete.astype(bool), km, tau_eff, cfg.g_floor)
            oof.ibs_covered[te_ix] = not ibs_reason
            for rep in REPS:
                used[rep][k] = (tr_ix.copy(), te_ix.copy())
                fit = fit_fold(Xs[rep][tr_ix], ttr, etr, Xs[rep][te_ix], cfg, inner_seed=seed + k)
                flags[k]["scaler"] &= fit.scaler_fit_on_train_only
                flags[k]["alpha"] &= fit.alpha_selected_without_test
                rank = within_fold_rank(fit.risk)
                oof.rank[rep][te_ix] = rank
                h, u = backend.per_fold(ttr, etr, tte, ete, fit.risk, tau_q, cfg.g_floor)
                base = {"cohort": cohort, "endpoint": endpoint, "seed": seed, "fold": k, "representation": names[rep]}
                for i, ix in enumerate(te_ix):
                    out.predictions.append({**base, "patient_id": P[ix], "risk": float(fit.risk[i]), "time": float(tte[i]), "event": int(ete[i]),
                                            "risk_rank_in_fold": float(rank[i]), "alpha": fit.alpha})
                common = {**base, "alpha": fit.alpha, "cox_converged": fit.converged, "tau_eff": tau_eff, "n_test": len(te_ix), "n_test_events": int(ete.sum())}
                for m, v in (("harrell_c", h), ("uno_c", u)):
                    out.fold_metrics.append({**common, "metric": m, "value": v, "status": "ok" if np.isfinite(v) else "skipped",
                                             "reason": "" if np.isfinite(v) else ("no_comparable_pairs" if m == "harrell_c" else "no_ipcw_pairs")})
                    out.fold_counts[(rep, m)][0] += int(np.isfinite(v))
                if ibs_reason:
                    out.fold_metrics.append({**common, "metric": "ibs", "value": float("nan"), "status": "skipped", "reason": ibs_reason})
                else:
                    terms = brier_contributions(ttr, etr.astype(bool), tte, ete.astype(bool), fit.surv_fn(grid), grid)
                    contrib = integrate_rows(terms, grid)
                    oof.ibs_contrib[rep][te_ix] = contrib
                    out.fold_metrics.append({**common, "metric": "ibs", "value": float(contrib.mean()), "status": "ok", "reason": ""})
                    out.fold_counts[(rep, "ibs")][0] += 1
        # attempted folds per (rep, metric) = folds of valid seeds
        if seed_ok:
            for rep in REPS:
                for m in METRICS:
                    out.fold_counts[(rep, m)][1] += cfg.n_folds
            out.seeds_used.append(seed)
            out.oofs.append(oof)
        # split audit (from the index sets ACTUALLY used by each representation)
        for k in range(cfg.n_folds):
            tr_ix, te_ix = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
            code, detail = status[k]
            skipped = bool(code or not seed_ok)
            reason = code or ("" if seed_ok else "seed_excluded")
            row = {"cohort": cohort, "endpoint": endpoint, "seed": seed, "fold": k,
                   "n_train_patients": len(tr_ix), "n_test_patients": len(te_ix), "n_train_events": int(event[tr_ix].sum()), "n_test_events": int(event[te_ix].sum()),
                   "skipped": skipped, "skip_reason": reason, "skip_detail": detail or ("" if seed_ok else out.seeds_skipped[seed])}
            if skipped:
                row.update(patient_overlap=assert_no_overlap(P[tr_ix], P[te_ix], f"{cohort} {endpoint} seed {seed} fold {k}"),
                           full_eaf_same_patients=True, full_eaf_same_folds=True, scaler_fit_on_train_only="", censoring_fit_on_train_only="",
                           alpha_selected_without_test="")
            else:
                (trf, tef), (tre, tee) = used["full"][k], used["eaf"][k]
                overlap = assert_no_overlap(P[trf], P[tef], f"{cohort} {endpoint} seed {seed} fold {k} (full)") + \
                    assert_no_overlap(P[tre], P[tee], f"{cohort} {endpoint} seed {seed} fold {k} (eaf)")
                row.update(patient_overlap=overlap,
                           full_eaf_same_patients=bool(set(P[trf]) == set(P[tre]) and set(P[tef]) == set(P[tee])),
                           full_eaf_same_folds=bool(np.array_equal(np.sort(trf), np.sort(tre)) and np.array_equal(np.sort(tef), np.sort(tee))),
                           scaler_fit_on_train_only=flags[k]["scaler"], censoring_fit_on_train_only=flags[k]["cens"],
                           alpha_selected_without_test=flags[k]["alpha"])
            out.split_audit.append(row)

    if out.oofs:
        nb = cfg.n_bootstrap if n_bootstrap is None else n_bootstrap
        M = draw_patient_weights(n, nb, bootstrap_rng(cfg, cohort, endpoint)) if nb > 0 else np.zeros((0, n))
        out.bootstrap = pooled_paired_bootstrap(time, event, out.oofs, M)
    return out


def split_audit_ok(rows: Sequence[dict]) -> bool:
    ok = bool(rows)
    for r in rows:
        if int(r["patient_overlap"]) != 0 or r["full_eaf_same_patients"] is not True or r["full_eaf_same_folds"] is not True:
            return False
        if not r["skipped"] and not (r["scaler_fit_on_train_only"] is True and r["censoring_fit_on_train_only"] is True and r["alpha_selected_without_test"] is True):
            return False
    return ok


# --------------------------------------------------------------------------
# Result rows
# --------------------------------------------------------------------------
TASK_FIELDS = ("cohort", "endpoint", "endpoint_tier", "eligibility", "representation", "metric", "mean_over_seeds", "sd_across_seeds", "n_seeds",
               "n_patients", "n_events", "event_rate", "n_folds_used", "n_folds_skipped")
DELTA_FIELDS = ("cohort", "endpoint", "endpoint_tier", "eligibility", "metric", "metric_tier", "mean_full", "mean_eaf", "delta_mean", "delta_direction",
                "delta_favours_eaf", "ci_low", "ci_high", "n_seeds", "n_patients", "n_events", "n_bootstrap_valid", "n_bootstrap_invalid", "invalid_reasons")
EXCLUSION_FIELDS = ("cohort", "endpoint", "reason")
SPLIT_FIELDS = ("cohort", "endpoint", "seed", "fold", "n_train_patients", "n_test_patients", "patient_overlap", "full_eaf_same_patients", "full_eaf_same_folds",
                "n_train_events", "n_test_events", "scaler_fit_on_train_only", "censoring_fit_on_train_only", "alpha_selected_without_test", "skipped",
                "skip_reason", "skip_detail")
PRED_FIELDS = ("cohort", "endpoint", "seed", "fold", "patient_id", "representation", "risk", "time", "event", "risk_rank_in_fold", "alpha")
FOLD_METRIC_FIELDS = ("cohort", "endpoint", "seed", "fold", "representation", "metric", "value", "status", "reason", "tau_eff", "alpha", "cox_converged",
                      "n_test", "n_test_events")
AUDIT_FIELDS = ("cohort", "endpoint", "endpoint_tier", "n_patients_cdr", "n_with_full", "n_with_eaf", "n_with_both", "n_valid", "n_events", "event_rate",
                "median_followup", "n_patients_multi_wsi", "eligibility", "reason", "n_dropped")


def outcome_rows(data: EndpointData, out: PairedOutcome, cfg: SurvivalConfig) -> tuple[list[dict], list[dict]]:
    """(task_results rows, paired_delta rows) for one cohort x endpoint."""
    names = {"full": cfg.baseline_name, "eaf": cfg.eaf_name}
    a = data.audit
    common = {"cohort": data.cohort, "endpoint": data.endpoint, "endpoint_tier": data.tier, "eligibility": data.eligibility}
    task_rows, delta_rows = [], []
    pb = out.bootstrap
    if pb is None:
        return task_rows, delta_rows
    for m in METRICS:
        for rep in REPS:
            v = pb.point[m][rep]
            used, attempted = out.fold_counts[(rep, m)]
            task_rows.append({**common, "representation": names[rep], "metric": m, "mean_over_seeds": float(np.nanmean(v)),
                              "sd_across_seeds": float(np.nanstd(v, ddof=1)) if np.isfinite(v).sum() > 1 else float("nan"), "n_seeds": len(out.seeds_used),
                              "n_patients": a["n_valid"], "n_events": a["n_events"], "event_rate": a["event_rate"], "n_folds_used": used,
                              "n_folds_skipped": attempted - used})
        s = summarise_delta(pb, m, cfg.ci_level)
        delta_rows.append({**common, "metric": m, "metric_tier": METRIC_TIER[m], "mean_full": s["mean_full"], "mean_eaf": s["mean_eaf"],
                           "delta_mean": s["delta_mean"], "delta_direction": METRIC_DIRECTION[m], "delta_favours_eaf": delta_favours_eaf(m, s["delta_mean"]),
                           "ci_low": s["ci_low"], "ci_high": s["ci_high"], "n_seeds": len(out.seeds_used), "n_patients": a["n_valid"], "n_events": a["n_events"],
                           "n_bootstrap_valid": s["n_bootstrap_valid"], "n_bootstrap_invalid": s["n_bootstrap_invalid"], "invalid_reasons": s["invalid_reasons"]})
    return task_rows, delta_rows
