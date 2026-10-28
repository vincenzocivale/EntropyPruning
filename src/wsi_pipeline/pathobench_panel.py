"""Frozen PathoBench panel `pathobench_panel_v1`: Full vs EAF on OFFICIAL PathoBench splits.

Protocol (fixed before any performance was seen; see configs/registry/pathobench_panel.toml):

* OFFICIAL `k=all.tsv` splits only (fold_0..fold_{k-1}; 5 columns = k-fold partition, 50 columns =
  independent Monte-Carlo resamples, read via `pathobench_eval.classify_fold_semantics`). Never regenerated.
* Same samples / cases / labels / folds for Full and EAF (one sample table feeds both; asserted).
* CLASSIFICATION probe = the repo's strict linear probe (`pathobench_eval.STRICT_LINEAR_PROBE_LOGREG_KWARGS`)
  = the Patho-Bench default LogisticRegression(C=0.5, balanced, max_iter=10000) on raw embeddings, no scaler
  (corrected 2026-10-09; the previous C=1 + StandardScaler results are invalid). No validation column exists in the official files -> hyper-parameters fixed a priori.
* PRIMARY aggregation: k-fold -> pooled out-of-fold score of each case; Monte-Carlo -> per-case mean of the
  probabilities over the folds where it was held out. Metrics on the pooled per-case scores. The mean over folds
  of per-fold metrics is reported as SECONDARY descriptive columns.
* PAIRED uncertainty: case-clustered bootstrap, ONE shared case draw per replicate for Full and EAF
  (`repeated_cv_bootstrap.draw_patient_weights` / `weighted_metrics`). Delta = EAF - Full.
* Eligibility from label counts only (minority unique test cases 10 / 20; survival events 20 / 40).
* Survival tasks are delegated to `pathobench_survival.run_survival_task` (see `SURVIVAL CONTRACT` below).

SURVIVAL CONTRACT (read from src/wsi_pipeline/pathobench_survival.py):

    run_survival_task(task_id: str, feats_full, feats_eaf, times, events, case_ids, folds, *, seeds, n_bootstrap) -> dict

    one row per CASE (slides mean-pooled with the same rule as classification), folds = list of (train_idx, test_idx)
    integer arrays taken as-is from the official split, events 1 = observed. The evaluator uses its own frozen config
    (configs/registry/tcga_survival.toml) for the Cox head, tau, IBS grid, bootstrap seed and CI level. The returned
    dict's `pooled`, `mean_over_folds`, `paired_deltas`, `oof_risks`, `split_audit`, `skipped` rows are passed through
    into task_results / paired_deltas / predictions / split_audit; nothing is recomputed here.
"""
from __future__ import annotations

import csv
import hashlib
import importlib
import json
import math
import platform
import tomllib
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from src.wsi_pipeline import external_benchmark as eb
from src.wsi_pipeline.paired_comparison import PairedComparisonError
from src.wsi_pipeline.pathobench_eval import (STRICT_LINEAR_PROBE_LOGREG_KWARGS, STRICT_LINEAR_PROBE_PREPROCESSING,
                                              classify_fold_semantics, strict_linear_probe_classifier)
from src.wsi_pipeline.repeated_cv_bootstrap import draw_patient_weights, weighted_metrics

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "registry" / "pathobench_panel.toml"
TASKS_TOML = REPO_ROOT / "configs" / "registry" / "tasks.toml"
DATASETS_TOML = REPO_ROOT / "configs" / "registry" / "datasets.toml"
RESULT_SUBPATH = Path("results") / "wsi_evaluation" / "pathobench_panel"

BINARY_METRICS = ("auroc", "auprc", "balanced_accuracy", "macro_f1")
MULTICLASS_METRICS = ("macro_auroc_ovr", "balanced_accuracy", "macro_f1")
SURVIVAL_METRICS = ("uno_c", "harrell_c", "ibs")
METRIC_TIER = {"auroc": "primary", "auprc": "primary", "macro_auroc_ovr": "primary", "uno_c": "primary",
               "balanced_accuracy": "secondary", "macro_f1": "secondary", "harrell_c": "secondary", "ibs": "secondary"}
LOWER_IS_BETTER = {"ibs"}

ELIG_PRIMARY, ELIG_SECONDARY, ELIG_EXCLUDED = "primary", "secondary_low_power", "excluded"
# machine-readable reasons
R_SPLIT_MISSING, R_SPLIT_UNREADABLE = "split_file_missing", "split_file_unreadable"
R_REGISTRY, R_SINGLE_CLASS = "registry_mismatch", "single_class"
R_MINORITY, R_EVENTS = "minority_class_lt_10_cases", "events_lt_20"
R_CACHE, R_AMBIG = "representation_cache_incomplete", "ambiguous_case_mapping"
R_SURV_MODULE, R_FOLDVALUES = "survival_module_unavailable", "unsupported_fold_values"
R_NO_EVENTS = "no_survival_fields"

PREDICTION_FIELDS = ("dataset", "task", "representation", "fold", "sample_id", "case_id", "y_true", "y_score", "risk", "time", "event")
TASK_RESULT_FIELDS = ("dataset", "task", "family", "task_type", "eligibility", "representation", "metric", "metric_tier", "value_pooled",
                      "mean_over_folds", "sd_over_folds", "n_folds", "n_test_cases", "n_test_samples", "class_or_event_counts")
PAIRED_DELTA_FIELDS = ("dataset", "task", "family", "task_type", "eligibility", "metric", "metric_tier", "mean_full", "mean_eaf", "delta",
                       "delta_direction", "delta_favours_eaf", "ci_low", "ci_high", "n_test_cases", "n_bootstrap_valid",
                       "n_bootstrap_invalid", "invalid_reasons")
FAMILY_FIELDS = ("family", "n_tasks_primary", "n_tasks_secondary_low_power", "n_tasks_excluded", "metric", "n_primary_tasks_in_macro",
                 "macro_mean_full", "macro_mean_eaf", "macro_mean_delta", "delta_direction", "note")
EXCLUSION_FIELDS = ("dataset", "task", "reason", "detail")
MANIFEST_FIELDS = ("panel_id", "dataset", "task", "family", "task_type_expected", "sample_unit", "split_path", "status", "reason")
AUDIT_FIELDS = ("dataset", "task", "family", "task_type", "task_type_registry", "sample_unit", "fold_semantics", "n_folds", "raw_path_exists",
                "n_split_slides", "n_split_cases", "n_labeled_slides", "cache_full_slides", "cache_full_frac", "cache_eaf_slides",
                "cache_eaf_frac", "n_paired_slides", "n_analysed_samples", "n_test_unique_cases", "class_or_event_counts",
                "minority_or_events", "eligibility", "eligibility_basis", "readiness", "blocker", "split_sha256", "notes")
SPLIT_AUDIT_FIELDS = ("dataset", "task", "fold", "n_train", "n_test", "case_overlap_train_test", "full_eaf_same_test_samples",
                      "full_eaf_same_labels", "scaler_fit_on_train_only", "official_split_used", "no_random_split", "passed", "detail")


class PanelError(ValueError):
    pass


class SplitAuditError(PanelError):
    pass


class PanelPairingError(PairedComparisonError):
    pass


class SurvivalContractError(PanelError):
    pass


# ------------------------------------------------------------------------------------------ config


@dataclass(frozen=True)
class PanelTask:
    dataset: str
    split_task: str
    registry_task_id: str
    family: str
    expected_type: str
    sample_unit: str
    event_col: str = ""
    time_col: str = ""

    @property
    def task_id(self) -> str:
        return f"{self.dataset}/{self.split_task}"

    @property
    def is_survival(self) -> bool:
        return self.expected_type == "survival"


@dataclass(frozen=True)
class PanelConfig:
    panel_id: str
    path: str
    config_sha256: str
    splits_subdir: str
    baseline: str
    representation: str
    n_bootstrap: int
    bootstrap_seed: int
    classification_seed: int
    survival_seeds: tuple[int, ...]
    min_cache_coverage: float
    threshold: float
    cls_min_excluded_below: int
    cls_min_primary: int
    surv_min_excluded_below: int
    surv_min_primary: int
    rep_subdir: Mapping[str, str]
    rep_registry_id: Mapping[str, str]
    datasets: Mapping[str, Mapping[str, str]]
    tasks: tuple[PanelTask, ...]
    raw: Mapping[str, Any] = field(default_factory=dict, compare=False)

    @property
    def rep_names(self) -> tuple[str, str]:
        return self.baseline, self.representation


def load_panel_config(path: Path | None = None) -> PanelConfig:
    path = Path(path or DEFAULT_CONFIG)
    text = path.read_bytes()
    d = tomllib.loads(text.decode("utf-8"))
    p, el = d["panel"], d["eligibility"]
    reps = d["representations"]
    cfg = PanelConfig(
        panel_id=p["panel_id"], path=str(path), config_sha256=hashlib.sha256(text).hexdigest(), splits_subdir=p["splits_subdir"],
        baseline=p["baseline"], representation=p["representation"], n_bootstrap=int(p["n_bootstrap"]),
        bootstrap_seed=int(p["bootstrap_seed"]), classification_seed=int(p["classification_seed"]),
        survival_seeds=tuple(int(s) for s in p["survival_seeds"]), min_cache_coverage=float(p["min_cache_coverage"]),
        threshold=float(p.get("threshold", 0.5)),
        cls_min_excluded_below=int(el["classification"]["min_minority_cases_excluded_below"]),
        cls_min_primary=int(el["classification"]["min_minority_cases_primary"]),
        surv_min_excluded_below=int(el["survival"]["min_events_excluded_below"]),
        surv_min_primary=int(el["survival"]["min_events_primary"]),
        rep_subdir={k: v["subdir"] for k, v in reps.items()}, rep_registry_id={k: v.get("registry_id", "") for k, v in reps.items()},
        datasets={k: dict(v) for k, v in d.get("datasets", {}).items()},
        tasks=tuple(PanelTask(**{k: t.get(k, "") for k in PanelTask.__dataclass_fields__}) for t in d["tasks"]), raw=d)
    if cfg.baseline not in reps or cfg.representation not in reps:
        raise PanelError("baseline/representation must both be declared under [representations]")
    ids = [t.task_id for t in cfg.tasks]
    if len(set(ids)) != len(ids):
        raise PanelError("duplicate panel task ids")
    for t in cfg.tasks:
        if t.sample_unit not in ("slide", "case"):
            raise PanelError(f"{t.task_id}: sample_unit must be slide|case")
        if t.dataset not in cfg.datasets:
            raise PanelError(f"{t.task_id}: dataset {t.dataset!r} has no [datasets.*] entry")
        if t.is_survival and (not t.event_col or not t.time_col):
            raise PanelError(f"{t.task_id}: survival task needs event_col/time_col")
    if cfg.cls_min_excluded_below > cfg.cls_min_primary or cfg.surv_min_excluded_below > cfg.surv_min_primary:
        raise PanelError("eligibility thresholds inconsistent")
    return cfg


def _load_toml_table(path: Path, key: str) -> dict:
    try:
        return tomllib.loads(Path(path).read_text(encoding="utf-8")).get(key, {})
    except OSError:
        return {}


def cache_key_of(cfg: PanelConfig, dataset: str, datasets_toml: Path = DATASETS_TOML) -> str:
    ck = cfg.datasets.get(dataset, {}).get("cache_key", "")
    return ck or _load_toml_table(datasets_toml, "datasets").get(dataset, {}).get("cache_key", "")


# ------------------------------------------------------------------------------------ official splits


@dataclass(frozen=True)
class OfficialSplit:
    path: str
    sha256: str
    fold_columns: tuple[str, ...]
    semantics: str                      # k_fold | monte_carlo
    slide_ids: tuple[str, ...]
    case_ids: tuple[str, ...]
    labels: tuple[str, ...]             # raw label string ("" if missing)
    event: tuple[float, ...] = ()
    time: tuple[float, ...] = ()
    folds: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=object), compare=False)   # (n_rows, n_folds) 'train'/'test'

    @property
    def n_rows(self) -> int:
        return len(self.slide_ids)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_official_split(path: Path, label_col: str, *, event_col: str = "", time_col: str = "") -> OfficialSplit:
    """Read k=all.tsv AS IS. Fold semantics come from the column count (raises on an unknown count)."""
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        cols = list(reader.fieldnames or [])
        rows = list(reader)
    fold_cols = [c for c in cols if c.startswith("fold_")]
    for need in ("case_id", "slide_id", *( [label_col] if label_col else [] ), *([event_col, time_col] if event_col else [])):
        if need not in cols:
            raise PanelError(f"{path}: missing column {need!r} (columns: {cols[:8]}...)")
    semantics = classify_fold_semantics(fold_cols)
    slide_ids = [r["slide_id"] for r in rows]
    if len(set(slide_ids)) != len(slide_ids):
        raise PanelError(f"{path}: duplicate slide_id rows")
    folds = np.array([[r[c] for c in fold_cols] for r in rows], dtype=object).reshape(len(rows), len(fold_cols))
    bad = sorted({str(v) for v in np.unique(folds.astype(str))} - {"train", "test"})
    if bad:
        raise PanelError(f"{R_FOLDVALUES}: {path.name} has fold values {bad[:5]} (only train/test supported)")
    ev = tuple(_float(r[event_col]) for r in rows) if event_col else ()
    tm = tuple(_float(r[time_col]) for r in rows) if time_col else ()
    return OfficialSplit(path=str(path), sha256=file_sha256(path), fold_columns=tuple(fold_cols), semantics=semantics,
                         slide_ids=tuple(slide_ids), case_ids=tuple(r["case_id"] for r in rows),
                         labels=tuple((r[label_col] or "").strip() if label_col else "" for r in rows), event=ev, time=tm, folds=folds)


def _float(x: str) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


# ------------------------------------------------------------------------------------------ samples


@dataclass
class SampleTable:
    """The ONE table of evaluation samples shared by Full and EAF."""
    sample_ids: list[str]
    case_ids: list[str]
    slide_ids: list[list[str]]
    labels: list[str]                   # raw label strings (classification)
    folds: np.ndarray                   # (n, n_folds) of 'train' / 'test'
    fold_columns: tuple[str, ...]
    event: np.ndarray | None = None
    time: np.ndarray | None = None

    @property
    def n(self) -> int:
        return len(self.sample_ids)


def build_sample_table(split: OfficialSplit, keep: np.ndarray, unit: str, *, survival: bool = False) -> SampleTable:
    """`keep`: bool mask over split rows (labelled AND embedded in both representations). unit 'slide' keeps slide
    samples; 'case' groups slides by case_id (labels / folds / survival fields of a case must agree, else the mapping is
    ambiguous and PanelError(ambiguous_case_mapping) is raised -- never forced)."""
    idx = np.flatnonzero(keep)
    groups: dict[str, list[int]] = {}
    for i in idx:
        key = split.slide_ids[i] if unit == "slide" else split.case_ids[i]
        groups.setdefault(key, []).append(int(i))
    sids, cids, slides, labs, folds, evs, tms = [], [], [], [], [], [], []
    for key in sorted(groups):
        rows = groups[key]
        if unit == "case":
            if not survival and len({split.labels[r] for r in rows}) > 1:
                raise PanelError(f"{R_AMBIG}: case {key!r} has slides with different labels {sorted({split.labels[r] for r in rows})}")
            if any(not np.array_equal(split.folds[r], split.folds[rows[0]]) for r in rows):
                raise PanelError(f"{R_AMBIG}: case {key!r} has slides in different train/test roles within a fold column")
            if survival and (len({(split.event[r], split.time[r]) for r in rows}) > 1):
                raise PanelError(f"{R_AMBIG}: case {key!r} has slides with different survival fields")
        r0 = rows[0]
        sids.append(key)
        cids.append(split.case_ids[r0])
        slides.append([split.slide_ids[r] for r in rows])
        labs.append(split.labels[r0])
        folds.append(split.folds[r0])
        if survival:
            evs.append(split.event[r0])
            tms.append(split.time[r0])
    return SampleTable(sids, cids, slides, labs, np.array(folds, dtype=object).reshape(len(sids), len(split.fold_columns)),
                       split.fold_columns, np.array(evs) if survival else None, np.array(tms) if survival else None)


def case_overlap(tbl: SampleTable, fold_idx: int) -> int:
    tr = {tbl.case_ids[i] for i in range(tbl.n) if tbl.folds[i, fold_idx] == "train"}
    te = {tbl.case_ids[i] for i in range(tbl.n) if tbl.folds[i, fold_idx] == "test"}
    return len(tr & te)


def sort_classes(labels: Sequence[str]) -> list[str]:
    u = sorted(set(labels))
    try:
        return sorted(u, key=lambda s: float(s))
    except ValueError:
        return u


def tested_mask(tbl: SampleTable) -> np.ndarray:
    return (tbl.folds == "test").any(axis=1)


def unique_cases_per_class(tbl: SampleTable, classes: Sequence[str]) -> dict[str, int]:
    tm = tested_mask(tbl)
    return {c: len({tbl.case_ids[i] for i in range(tbl.n) if tm[i] and tbl.labels[i] == c}) for c in classes}


def event_counts(tbl: SampleTable) -> dict[str, int]:
    tm = tested_mask(tbl)
    ev = {tbl.case_ids[i] for i in range(tbl.n) if tm[i] and tbl.event[i] == 1}
    ce = {tbl.case_ids[i] for i in range(tbl.n) if tm[i] and tbl.event[i] == 0}
    return {"events": len(ev), "censored": len(ce)}


def eligibility(cfg: PanelConfig, task: PanelTask, tbl: SampleTable | None) -> tuple[str, str, dict, str]:
    """Label counts only. -> (eligibility, reason, counts, minority_or_events)."""
    if tbl is None or tbl.n == 0:
        return ELIG_EXCLUDED, R_SINGLE_CLASS if not task.is_survival else R_NO_EVENTS, {}, "0"
    if task.is_survival:
        c = event_counts(tbl)
        return _tier(c["events"], cfg.surv_min_excluded_below, cfg.surv_min_primary, R_EVENTS, c)
    classes = sort_classes(tbl.labels)
    if len(classes) < 2:
        return ELIG_EXCLUDED, R_SINGLE_CLASS, {c: int(sum(1 for i in range(tbl.n) if tbl.labels[i] == c)) for c in classes}, "0"
    counts = unique_cases_per_class(tbl, classes)
    return _tier(min(counts.values()), cfg.cls_min_excluded_below, cfg.cls_min_primary, R_MINORITY, counts)


def _tier(n: int, lo: int, hi: int, reason: str, counts: dict) -> tuple[str, str, dict, str]:
    if n < lo:
        return ELIG_EXCLUDED, reason, counts, str(n)
    return (ELIG_PRIMARY if n >= hi else ELIG_SECONDARY), "", counts, str(n)


def task_type_of(tbl: SampleTable | None, task: PanelTask) -> str:
    if task.is_survival:
        return "survival"
    if tbl is None or tbl.n == 0:
        return task.expected_type
    return "multiclass_classification" if len(set(tbl.labels)) > 2 else "binary_classification"


# ------------------------------------------------------------------------------------- embeddings


def embedding_available(cache_dir: Path, slide_id: str) -> bool:
    """Cheap existence + completeness check (no array read)."""
    p = Path(cache_dir) / f"{slide_id}.npyd"
    if p.is_dir():
        try:
            return bool(json.loads((p / "metadata.json").read_text()).get("complete", False)) and (p / "slide_embedding.npy").is_file()
        except (OSError, ValueError):
            return False
    return (Path(cache_dir) / f"{slide_id}.h5").is_file()


def load_slide_embedding(cache_dir: Path, slide_id: str) -> np.ndarray | None:
    if not embedding_available(cache_dir, slide_id):
        return None
    p = Path(cache_dir) / f"{slide_id}.npyd"
    try:
        if p.is_dir():
            return np.asarray(np.load(p / "slide_embedding.npy"), dtype=np.float32).reshape(-1)
        from src.wsi_pipeline.io import read_wsi_output_record
        return np.asarray(read_wsi_output_record(Path(cache_dir) / f"{slide_id}.h5").slide_embedding, dtype=np.float32).reshape(-1)
    except Exception:  # noqa: BLE001 -- corrupt file counts as missing
        return None


def resolve_rep_dirs(cfg: PanelConfig, caches_root: Path, overrides: Mapping[str, Mapping[str, Path]] | None = None,
                     datasets_toml: Path = DATASETS_TOML) -> Callable[[str, str], Path]:
    """(representation, dataset) -> embedding dir. overrides[rep] = {dataset: dir} or {'*': base with <cache_key> sub-dirs}."""
    ov = overrides or {}

    def resolve(rep: str, dataset: str) -> Path:
        o = dict(ov.get(rep, {}))
        if dataset in o:
            return Path(o[dataset])
        key = cache_key_of(cfg, dataset, datasets_toml)
        if "*" in o:
            return Path(o["*"]) / key
        return Path(caches_root) / "wsi_eaf" / key / cfg.rep_subdir[rep]
    return resolve


# ----------------------------------------------------------------------------------------- planning


@dataclass
class TaskPlan:
    task: PanelTask
    split_path: Path
    split: OfficialSplit | None = None
    table: SampleTable | None = None
    keep: np.ndarray | None = None
    task_type: str = ""
    task_type_registry: str = ""
    eligibility: str = ELIG_EXCLUDED
    eligibility_basis: str = ""
    counts: dict = field(default_factory=dict)
    minority_or_events: str = ""
    blocker: str = ""
    detail: str = ""
    notes: list[str] = field(default_factory=list)
    cov: dict[str, Any] = field(default_factory=dict)

    @property
    def ready(self) -> bool:
        return not self.blocker


def registry_check(task: PanelTask, split_path: Path, splits_root: Path, tasks_table: Mapping[str, Any]) -> tuple[str, str, str]:
    """-> (blocker, detail, registry_type). Empty registry_task_id -> not checked."""
    if not task.registry_task_id:
        return "", "", ""
    rt = tasks_table.get(task.registry_task_id)
    if rt is None:
        return R_REGISTRY, f"registry task {task.registry_task_id!r} not in tasks.toml", ""
    if rt.get("benchmark_family") != "pathobench":
        return R_REGISTRY, f"{task.registry_task_id} is not a pathobench task", rt.get("task_type", "")
    target = rt.get("canonical_target", "")
    raw_targets = {str(v).lower() for v in (rt.get("raw_target_columns") or {}).values()}
    if task.split_task.lower() not in ({target.lower()} | raw_targets):
        return R_REGISTRY, f"canonical_target {target!r} / raw targets {sorted(raw_targets)} do not match split task {task.split_task!r}", rt.get("task_type", "")
    src = rt.get("split_source")
    if src and not str(split_path).endswith(str(src).split("splits/", 1)[-1]):
        return R_REGISTRY, f"registry split_source {src!r} != resolved {split_path}", rt.get("task_type", "")
    return "", "", rt.get("task_type", "")


def plan_task(task: PanelTask, cfg: PanelConfig, data_root: Path, *, probe: Callable[[str, str, str], bool],
              tasks_table: Mapping[str, Any] | None = None, datasets_toml: Path = DATASETS_TOML) -> TaskPlan:
    """Build the per-task plan/audit. `probe(rep, dataset, slide_id)` says whether an embedding is usable."""
    splits_root = Path(data_root) / cfg.splits_subdir
    ds = cfg.datasets[task.dataset]
    split_path = splits_root / ds["split_dataset"] / task.split_task / "k=all.tsv"
    plan = TaskPlan(task=task, split_path=split_path)
    if not split_path.is_file():
        plan.blocker, plan.detail = R_SPLIT_MISSING, str(split_path)
        plan.task_type = task.expected_type
        return plan
    try:
        plan.split = split = load_official_split(split_path, task.split_task if not task.is_survival else "",
                                                 event_col=task.event_col, time_col=task.time_col)
    except (PanelError, ValueError, KeyError) as exc:
        plan.blocker = R_FOLDVALUES if R_FOLDVALUES in str(exc) else R_SPLIT_UNREADABLE
        plan.detail = str(exc)
        plan.task_type = task.expected_type
        return plan
    plan.notes.append(f"official split {split.semantics} with {len(split.fold_columns)} fold columns; no validation column -> hyperparameters fixed a priori")
    reg_block, reg_detail, plan.task_type_registry = registry_check(
        task, split_path, splits_root, tasks_table if tasks_table is not None else _load_toml_table(TASKS_TOML, "tasks"))
    surv = task.is_survival
    labelled = np.array([(not math.isnan(split.event[i]) and not math.isnan(split.time[i])) if surv else split.labels[i] != ""
                         for i in range(split.n_rows)])
    rep_a, rep_b = cfg.rep_names
    have = {rep: np.array([probe(rep, task.dataset, s) for s in split.slide_ids]) for rep in (rep_a, rep_b)}
    n_lab = int(labelled.sum())
    paired = have[rep_a] & have[rep_b] & labelled
    plan.cov = {"n_split_slides": split.n_rows, "n_split_cases": len(set(split.case_ids)), "n_labeled": n_lab,
                "full_n": int((have[rep_a] & labelled).sum()), "eaf_n": int((have[rep_b] & labelled).sum()),
                "paired_n": int(paired.sum()), "full_frac": (have[rep_a] & labelled).sum() / max(n_lab, 1),
                "eaf_frac": (have[rep_b] & labelled).sum() / max(n_lab, 1)}
    cache_ok = min(plan.cov["full_frac"], plan.cov["eaf_frac"]) >= cfg.min_cache_coverage and n_lab > 0
    plan.eligibility_basis = "analysed_paired_slides" if cache_ok else "all_labelled_split_rows"
    plan.keep = paired if cache_ok else labelled
    try:
        plan.table = build_sample_table(split, plan.keep, task.sample_unit, survival=surv)
    except PanelError as exc:
        plan.blocker, plan.detail = R_AMBIG, str(exc)
        plan.task_type = task.expected_type
        return plan
    plan.task_type = task_type_of(plan.table, task)
    if plan.task_type_registry and plan.task_type_registry != plan.task_type and not surv:
        plan.notes.append(f"observed type {plan.task_type} differs from registry type {plan.task_type_registry}; observed type is run")
    for fi in range(len(split.fold_columns)):
        ov = case_overlap(plan.table, fi)
        if ov:
            raise SplitAuditError(f"{task.task_id} {split.fold_columns[fi]}: {ov} case(s) in both train and test of an official split")
    plan.eligibility, elig_reason, plan.counts, plan.minority_or_events = eligibility(cfg, task, plan.table)
    if reg_block:
        plan.blocker, plan.detail = reg_block, reg_detail
    elif plan.eligibility == ELIG_EXCLUDED:
        plan.blocker, plan.detail = elig_reason, f"counts={json.dumps(plan.counts)} basis={plan.eligibility_basis}"
    elif not cache_ok:
        plan.blocker = R_CACHE
        plan.detail = (f"coverage of labelled split slides: {rep_a}={plan.cov['full_n']}/{n_lab} ({plan.cov['full_frac']:.3f}), "
                       f"{rep_b}={plan.cov['eaf_n']}/{n_lab} ({plan.cov['eaf_frac']:.3f}); required >= {cfg.min_cache_coverage}")
    return plan


# ---------------------------------------------------------------------------------------- metrics


def point_metrics(y_idx: np.ndarray, proba: np.ndarray, n_classes: int, threshold: float = 0.5) -> dict[str, float]:
    """Reference (sklearn) metrics on one evaluation set. proba: (n, K)."""
    from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score

    out: dict[str, float] = {}
    if len(set(y_idx.tolist())) < 2:
        return out
    if n_classes == 2:
        s = proba[:, 1]
        pred = (s >= threshold).astype(int)
        out["auroc"] = float(roc_auc_score(y_idx, s))
        out["auprc"] = float(average_precision_score(y_idx, s))
        out["balanced_accuracy"] = float(balanced_accuracy_score(y_idx, pred))
        out["macro_f1"] = float(f1_score(y_idx, pred, average="macro", labels=[0, 1], zero_division=0))
    else:
        pred = proba.argmax(1)
        if len(set(y_idx.tolist())) == n_classes:
            out["macro_auroc_ovr"] = float(roc_auc_score(y_idx, proba, multi_class="ovr", average="macro", labels=list(range(n_classes))))
        out["balanced_accuracy"] = float(balanced_accuracy_score(y_idx, pred))
        out["macro_f1"] = float(f1_score(y_idx, pred, average="macro", zero_division=0))
    return out


def weighted_multiclass_metrics(y_idx: np.ndarray, proba: np.ndarray, W: np.ndarray, n_classes: int,
                                metrics: Sequence[str] = MULTICLASS_METRICS) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Metrics of the weighted sample for each row of W (B, n). Replicates that lose ANY class are invalid (NaN).
    -> (metrics, lost_class_mask (B, K))."""
    y_idx = np.asarray(y_idx).astype(int)
    K = n_classes
    cw = np.stack([W @ (y_idx == c).astype(float) for c in range(K)], axis=1)
    lost = cw <= 0
    valid = ~lost.any(axis=1)
    out: dict[str, np.ndarray] = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        if "macro_auroc_ovr" in metrics:
            aucs = [weighted_metrics((y_idx == c).astype(int), proba[:, c], W, ("auroc",))["auroc"] for c in range(K)]
            out["macro_auroc_ovr"] = np.mean(np.stack(aucs), axis=0)
        pred = proba.argmax(1)
        tp = np.stack([W @ ((y_idx == c) & (pred == c)) for c in range(K)], axis=1)
        fp = np.stack([W @ ((y_idx != c) & (pred == c)) for c in range(K)], axis=1)
        fn = cw - tp
        if "balanced_accuracy" in metrics:
            out["balanced_accuracy"] = (tp / cw).mean(1)
        if "macro_f1" in metrics:
            den = 2 * tp + fp + fn
            out["macro_f1"] = np.where(den > 0, 2 * tp / den, 0.0).mean(1)
    for k in out:
        out[k] = np.where(valid, out[k], np.nan)
    return out, lost


def validate_metrics(seed: int = 0, atol: float = 1e-9) -> dict[str, Any]:
    """Runtime self-check: the implemented (weighted/bootstrap) metrics equal sklearn on fixed fixtures, and integer
    bootstrap weights equal explicit resampling. Raises PanelError on failure."""
    rng = np.random.default_rng(seed)
    n = 120
    yb = np.tile([0, 1], n // 2)
    sb = np.round(rng.random(n) * 0.5 + 0.4 * yb, 1)      # ties on purpose
    P2 = np.stack([1 - sb, sb], 1)
    ym = rng.integers(0, 4, n)
    Pm = rng.dirichlet(np.ones(4), n)
    Pm[np.arange(n), ym] += 0.5
    Pm /= Pm.sum(1, keepdims=True)
    ones = np.ones((1, n))
    checks: dict[str, float] = {}
    ref_b = point_metrics(yb, P2, 2)
    got_b = weighted_metrics(yb, sb, ones, BINARY_METRICS)
    for m in BINARY_METRICS:
        checks[f"binary_{m}"] = abs(float(got_b[m][0]) - ref_b[m])
    ref_m = point_metrics(ym, Pm, 4)
    got_m, _ = weighted_multiclass_metrics(ym, Pm, ones, 4)
    for m in MULTICLASS_METRICS:
        checks[f"multiclass_{m}"] = abs(float(got_m[m][0]) - ref_m[m])
    counts = draw_patient_weights(n, 3, rng)
    for b in range(3):
        idx = np.repeat(np.arange(n), counts[b].astype(int))
        rb = point_metrics(yb[idx], P2[idx], 2)
        gb = weighted_metrics(yb, sb, counts[b][None], BINARY_METRICS)
        for m in BINARY_METRICS:
            checks[f"resample_binary_{m}_{b}"] = abs(float(gb[m][0]) - rb[m])
        rm = point_metrics(ym[idx], Pm[idx], 4)
        gm, _ = weighted_multiclass_metrics(ym, Pm, counts[b][None], 4)
        for m in MULTICLASS_METRICS:
            checks[f"resample_multiclass_{m}_{b}"] = abs(float(gm[m][0]) - rm[m])
    worst = max(checks.values())
    if not worst <= atol:
        bad = {k: v for k, v in checks.items() if v > atol}
        raise PanelError(f"metric self-check failed vs sklearn: {bad}")
    return {"validated": True, "n_checks": len(checks), "max_abs_diff": worst, "atol": atol}


# ------------------------------------------------------------------------------- probe & pooling


def fit_predict_fold(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, n_classes: int, seed: int) -> tuple[np.ndarray, bool]:
    """Strict linear probe = Patho-Bench default (`pathobench_eval.strict_linear_probe_classifier`, raw embeddings,
    no scaler). -> (proba (n_te, K), train_only); nothing is fit outside the train fold, so train_only is always True."""
    clf = strict_linear_probe_classifier(seed).fit(X_tr, y_tr)
    P = np.zeros((X_te.shape[0], n_classes))
    P[:, clf.classes_.astype(int)] = clf.predict_proba(X_te)
    return P, True


#: rep -> fit(dataset, tbl, train_idx, test_idx, y_train, n_classes, seed) -> (proba (n_te, K), ok). Per-task trained
#: aggregators (e.g. TC-SSA, src/wsi_pipeline/tc_ssa.py) replace the linear probe for their own rep only; same folds/metrics.
REP_FITTERS: dict[str, Callable] = {}


@dataclass
class RepResult:
    fold_rows: list[dict[str, Any]]            # prediction rows (per fold)
    fold_proba: dict[int, tuple[np.ndarray, np.ndarray]]   # fold idx -> (test sample idx, proba)
    pooled_idx: np.ndarray                     # sample indices in pooled set
    pooled_proba: np.ndarray                   # (m, K)
    per_fold_metrics: list[dict[str, float]]
    scaler_ok: list[bool]
    n_scored_folds: int


def run_representation(tbl: SampleTable, X: np.ndarray, classes: list[str], *, seed: int, threshold: float, dataset: str,
                       task: str, rep: str, semantics: str, min_train_classes: int = 2) -> RepResult:
    K = len(classes)
    cmap = {c: i for i, c in enumerate(classes)}
    y = np.array([cmap[l] for l in tbl.labels])
    fold_rows, fold_proba, per_fold, scaler_ok = [], {}, [], []
    acc = np.zeros((tbl.n, K))
    cnt = np.zeros(tbl.n)
    for fi, fname in enumerate(tbl.fold_columns):
        tr = np.flatnonzero(tbl.folds[:, fi] == "train")
        te = np.flatnonzero(tbl.folds[:, fi] == "test")
        if len(te) == 0 or len(set(y[tr].tolist())) < min_train_classes:
            if semantics == "k_fold":
                raise SplitAuditError(f"{dataset}/{task} {fname}: fold cannot be fit (n_test={len(te)}, train classes={len(set(y[tr].tolist()))})")
            per_fold.append({})
            scaler_ok.append(True)
            continue
        fit = REP_FITTERS.get(rep)
        P, ok = fit(dataset, tbl, tr, te, y[tr], K, seed) if fit else fit_predict_fold(X[tr], y[tr], X[te], K, seed)
        scaler_ok.append(ok)
        fold_proba[fi] = (te, P)
        acc[te] += P
        cnt[te] += 1
        per_fold.append(point_metrics(y[te], P, K, threshold))
        for j, i in enumerate(te):
            fold_rows.append({"dataset": dataset, "task": task, "representation": rep, "fold": fname, "sample_id": tbl.sample_ids[i],
                              "case_id": tbl.case_ids[i], "y_true": tbl.labels[i],
                              "y_score": (repr(float(P[j, 1])) if K == 2 else ";".join(f"{v:.8g}" for v in P[j]))})
    if semantics == "k_fold":
        tested = (tbl.folds == "test").sum(1)
        if not (tested == 1).all() or not (cnt == 1).all():
            raise SplitAuditError(f"{dataset}/{task}: k-fold split does not test each sample exactly once "
                                  f"(times tested min/max={int(tested.min())}/{int(tested.max())}, scored min/max={int(cnt.min())}/{int(cnt.max())})")
    pooled_idx = np.flatnonzero(cnt > 0)
    pooled = acc[pooled_idx] / cnt[pooled_idx, None]
    return RepResult(fold_rows, fold_proba, pooled_idx, pooled, per_fold, scaler_ok, sum(1 for f in fold_proba))


def assert_pairing(rows_a: Sequence[Mapping[str, Any]], rows_b: Sequence[Mapping[str, Any]], what: str = "") -> None:
    """Full and EAF must be scored on exactly the same (fold, sample) pairs with identical labels."""
    ka = [(r["fold"], r["sample_id"], r["case_id"], str(r["y_true"])) for r in rows_a]
    kb = [(r["fold"], r["sample_id"], r["case_id"], str(r["y_true"])) for r in rows_b]
    if sorted(ka) != sorted(kb):
        sa, sb = set(ka), set(kb)
        raise PanelPairingError(f"{what}: Full and EAF predictions cover different (fold, sample, case, label) sets; "
                                f"only-Full={sorted(sa - sb)[:3]} only-EAF={sorted(sb - sa)[:3]}")


def summarise_fold_metrics(per_fold: Sequence[Mapping[str, float]], metric: str) -> tuple[float, float, int]:
    v = np.array([m[metric] for m in per_fold if metric in m], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), 0
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else float("nan")), int(len(v))


# ---------------------------------------------------------------------------------- paired bootstrap


@dataclass
class BootResult:
    metric: str
    delta_reps: np.ndarray            # valid replicate deltas
    n_valid: int
    n_invalid: int
    invalid_reasons: dict[str, int]
    draw_digest: str


def clustered_shared_draw_bootstrap(y_idx: np.ndarray, proba_a: np.ndarray, proba_b: np.ndarray, clusters: Sequence[str], n_classes: int, *,
                                    metrics: Sequence[str], n_bootstrap: int, seed: int, task_id: str, chunk: int = 500) -> dict[str, BootResult]:
    """ONE case draw per replicate (multiplicities of cases, all slides of a drawn case follow it) shared by Full (a)
    and EAF (b), every metric. delta = b - a. Invalid replicates (lost class) are counted with reasons, never hidden."""
    y_idx = np.asarray(y_idx).astype(int)
    uniq, pidx = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), zlib.crc32(task_id.encode())]))
    digest = hashlib.sha256()
    reps: dict[str, list[np.ndarray]] = {m: [] for m in metrics}
    reasons: dict[str, dict[str, int]] = {m: {} for m in metrics}
    for lo in range(0, n_bootstrap, chunk):
        B = min(chunk, n_bootstrap - lo)
        counts = draw_patient_weights(len(uniq), B, rng)
        digest.update(counts.tobytes())
        W = counts[:, pidx]
        if n_classes == 2:
            ma = weighted_metrics(y_idx, proba_a[:, 1], W, metrics)
            mb = weighted_metrics(y_idx, proba_b[:, 1], W, metrics)
            wp, wn = W @ (y_idx == 1).astype(float), W @ (y_idx == 0).astype(float)
            lost_reason = np.where(wp <= 0, "lost_class_1", np.where(wn <= 0, "lost_class_0", ""))
        else:
            ma, lost = weighted_multiclass_metrics(y_idx, proba_a, W, n_classes, metrics)
            mb, _ = weighted_multiclass_metrics(y_idx, proba_b, W, n_classes, metrics)
            lost_reason = np.array(["" if not l.any() else "lost_class_" + "+".join(str(c) for c in np.flatnonzero(l)) for l in lost])
        for m in metrics:
            d = mb[m] - ma[m]
            reps[m].append(d)
            for r in lost_reason[~np.isfinite(d)]:
                key = r or "non_finite_metric"
                reasons[m][key] = reasons[m].get(key, 0) + 1
    out = {}
    for m in metrics:
        all_d = np.concatenate(reps[m])
        d = all_d[np.isfinite(all_d)]
        out[m] = BootResult(m, d, int(len(d)), int(len(all_d) - len(d)), reasons[m], digest.hexdigest())
    return out


def percentile_ci(d: np.ndarray) -> tuple[float, float]:
    if len(d) == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi)


# --------------------------------------------------------------------------------------- execution


@dataclass
class RunOutputs:
    predictions: list[dict] = field(default_factory=list)
    task_results: list[dict] = field(default_factory=list)
    paired: list[dict] = field(default_factory=list)
    split_audit: list[dict] = field(default_factory=list)
    audit_rows: list[dict] = field(default_factory=list)
    exclusions: list[dict] = field(default_factory=list)
    manifest: list[dict] = field(default_factory=list)
    provenance_tasks: dict[str, Any] = field(default_factory=dict)
    executed: list[str] = field(default_factory=list)
    patient_pairing_ok: bool = True
    official_split_ok: bool = True


def _counts_json(d: Mapping[str, int]) -> str:
    return json.dumps({str(k): int(v) for k, v in d.items()}, sort_keys=True)


def audit_row(plan: TaskPlan, cfg: PanelConfig, raw_exists: bool) -> dict[str, Any]:
    s, c = plan.split, plan.cov
    return {"dataset": plan.task.dataset, "task": plan.task.split_task, "family": plan.task.family, "task_type": plan.task_type,
            "task_type_registry": plan.task_type_registry, "sample_unit": plan.task.sample_unit,
            "fold_semantics": s.semantics if s else "", "n_folds": len(s.fold_columns) if s else "", "raw_path_exists": raw_exists,
            "n_split_slides": c.get("n_split_slides", ""), "n_split_cases": c.get("n_split_cases", ""), "n_labeled_slides": c.get("n_labeled", ""),
            "cache_full_slides": c.get("full_n", ""), "cache_full_frac": _r(c.get("full_frac")),
            "cache_eaf_slides": c.get("eaf_n", ""), "cache_eaf_frac": _r(c.get("eaf_frac")), "n_paired_slides": c.get("paired_n", ""),
            "n_analysed_samples": plan.table.n if plan.table else "",
            "n_test_unique_cases": len({plan.table.case_ids[i] for i in np.flatnonzero(tested_mask(plan.table))}) if plan.table else "",
            "class_or_event_counts": _counts_json(plan.counts), "minority_or_events": plan.minority_or_events,
            "eligibility": plan.eligibility, "eligibility_basis": plan.eligibility_basis,
            "readiness": "ready" if plan.ready else "excluded", "blocker": plan.blocker,
            "split_sha256": s.sha256 if s else "", "notes": " | ".join(plan.notes + ([plan.detail] if plan.detail else []))}


def _r(x):
    return "" if x is None else round(float(x), 6)


def _split_audit_rows(plan: TaskPlan, folds_ok: Sequence[bool | None], scaler_ok: Mapping[str, Sequence[bool]], same_samples: bool, same_labels: bool,
                      official: bool) -> list[dict]:
    tbl, rows = plan.table, []
    for fi, fname in enumerate(tbl.fold_columns):
        ntr = int((tbl.folds[:, fi] == "train").sum())
        nte = int((tbl.folds[:, fi] == "test").sum())
        ov = case_overlap(tbl, fi)
        so = bool(scaler_ok and all(v[fi] for v in scaler_ok.values())) if scaler_ok else True
        passed = ov == 0 and same_samples and same_labels and so and official
        rows.append({"dataset": plan.task.dataset, "task": plan.task.split_task, "fold": fname, "n_train": ntr, "n_test": nte,
                     "case_overlap_train_test": ov, "full_eaf_same_test_samples": same_samples, "full_eaf_same_labels": same_labels,
                     "scaler_fit_on_train_only": so, "official_split_used": official, "no_random_split": True, "passed": passed, "detail": ""})
    return rows


def official_split_used(plan: TaskPlan) -> bool:
    """Every retained sample's fold vector equals the corresponding row(s) of the file, as read from disk again."""
    fresh = load_official_split(plan.split_path, plan.task.split_task if not plan.task.is_survival else "",
                                event_col=plan.task.event_col, time_col=plan.task.time_col)
    if fresh.sha256 != plan.split.sha256 or fresh.fold_columns != plan.split.fold_columns:
        return False
    pos = {s: i for i, s in enumerate(fresh.slide_ids)}
    for i in range(plan.table.n):
        if any(s not in pos or not np.array_equal(fresh.folds[pos[s]], plan.table.folds[i]) for s in plan.table.slide_ids[i]):
            return False
    return True


def _mean_pool(slide_ids: Sequence[str], emb: Mapping[str, np.ndarray]) -> np.ndarray:
    return np.mean([emb[s] for s in slide_ids], axis=0).astype(np.float32)


def run_classification_task(plan: TaskPlan, cfg: PanelConfig, embeddings: Mapping[str, Mapping[str, np.ndarray]], out: RunOutputs, *,
                            n_bootstrap: int) -> None:
    task, tbl, split = plan.task, plan.table, plan.split
    rep_a, rep_b = cfg.rep_names
    classes = sort_classes(tbl.labels)
    K = len(classes)
    cmap = {c: i for i, c in enumerate(classes)}
    y = np.array([cmap[l] for l in tbl.labels])
    X = {rep: np.stack([_mean_pool(s, embeddings[rep]) for s in tbl.slide_ids]) for rep in (rep_a, rep_b)}
    res = {rep: run_representation(tbl, X[rep], classes, seed=cfg.classification_seed, threshold=cfg.threshold, dataset=task.dataset,
                                   task=task.split_task, rep=rep, semantics=split.semantics) for rep in (rep_a, rep_b)}
    assert_pairing(res[rep_a].fold_rows, res[rep_b].fold_rows, task.task_id)
    if not np.array_equal(res[rep_a].pooled_idx, res[rep_b].pooled_idx):
        raise PanelPairingError(f"{task.task_id}: pooled sample sets differ between Full and EAF")
    pidx = res[rep_a].pooled_idx
    yp = y[pidx]
    metrics = MULTICLASS_METRICS if K > 2 else BINARY_METRICS
    ptest_cases = [tbl.case_ids[i] for i in pidx]
    counts = {c: len({tbl.case_ids[i] for i in pidx if tbl.labels[i] == c}) for c in classes}
    n_cases = len(set(ptest_cases))
    pooled = {rep: point_metrics(yp, res[rep].pooled_proba, K, cfg.threshold) for rep in (rep_a, rep_b)}
    # bootstrap point estimate must equal the sklearn point estimate (self-consistency of the two code paths)
    ones = np.ones((1, len(pidx)))
    for rep in (rep_a, rep_b):
        if K == 2:
            wm = weighted_metrics(yp, res[rep].pooled_proba[:, 1], ones, BINARY_METRICS)
        else:
            wm, _ = weighted_multiclass_metrics(yp, res[rep].pooled_proba, ones, K)
        for m in metrics:
            if m in pooled[rep] and abs(float(wm[m][0]) - pooled[rep][m]) > 1e-9:
                raise PanelError(f"{task.task_id} {rep} {m}: bootstrap-path point estimate != sklearn ({wm[m][0]} vs {pooled[rep][m]})")
    for rep in (rep_a, rep_b):
        for m in metrics:
            mf, sd, nf = summarise_fold_metrics(res[rep].per_fold_metrics, m)
            out.task_results.append({"dataset": task.dataset, "task": task.split_task, "family": task.family, "task_type": plan.task_type,
                                     "eligibility": plan.eligibility, "representation": rep, "metric": m, "metric_tier": METRIC_TIER[m],
                                     "value_pooled": pooled[rep].get(m, float("nan")), "mean_over_folds": mf, "sd_over_folds": sd, "n_folds": nf,
                                     "n_test_cases": n_cases, "n_test_samples": len(pidx), "class_or_event_counts": _counts_json(counts)})
        out.predictions += res[rep].fold_rows
    boot = clustered_shared_draw_bootstrap(yp, res[rep_a].pooled_proba, res[rep_b].pooled_proba, ptest_cases, K, metrics=metrics,
                                           n_bootstrap=n_bootstrap, seed=cfg.bootstrap_seed, task_id=task.task_id)
    for m in metrics:
        b = boot[m]
        lo, hi = percentile_ci(b.delta_reps)
        va, vb = pooled[rep_a].get(m, float("nan")), pooled[rep_b].get(m, float("nan"))
        delta = vb - va
        out.paired.append(paired_row(task, plan, m, va, vb, delta, lo, hi, n_cases, b.n_valid, b.n_invalid, b.invalid_reasons))
    same = True
    out.split_audit += _split_audit_rows(plan, None, {rep: res[rep].scaler_ok for rep in (rep_a, rep_b)}, same, same, official_split_used(plan))
    out.provenance_tasks[task.task_id] = {"draw_digest": boot[metrics[0]].draw_digest, "n_scored_folds": res[rep_a].n_scored_folds,
                                          "n_folds": len(tbl.fold_columns), "classes": classes, "positive_class": classes[-1] if K == 2 else None,
                                          "feature_dim": {rep: int(X[rep].shape[1]) for rep in (rep_a, rep_b)}}


def paired_row(task: PanelTask, plan: TaskPlan, metric: str, va: float, vb: float, delta: float, lo: float, hi: float, n_cases: int,
               n_valid: int, n_invalid: int, reasons: Mapping[str, int]) -> dict[str, Any]:
    lower = metric in LOWER_IS_BETTER
    return {"dataset": task.dataset, "task": task.split_task, "family": task.family, "task_type": plan.task_type,
            "eligibility": plan.eligibility, "metric": metric, "metric_tier": METRIC_TIER[metric], "mean_full": va, "mean_eaf": vb,
            "delta": delta, "delta_direction": "lower_is_better" if lower else "higher_is_better",
            "delta_favours_eaf": (bool(delta < 0) if lower else bool(delta > 0)) if np.isfinite(delta) else "",
            "ci_low": lo, "ci_high": hi, "n_test_cases": n_cases, "n_bootstrap_valid": n_valid, "n_bootstrap_invalid": n_invalid,
            "invalid_reasons": json.dumps(dict(reasons), sort_keys=True)}


def load_survival_runner() -> Callable | None:
    try:
        mod = importlib.import_module("src.wsi_pipeline.pathobench_survival")
    except ImportError:
        return None
    return getattr(mod, "run_survival_task", None)


def _jsonable_reasons(x) -> str:
    if isinstance(x, str):
        return x
    return json.dumps(x if x is not None else {}, sort_keys=True, default=str)


def run_survival_task_rows(plan: TaskPlan, cfg: PanelConfig, embeddings: Mapping[str, Mapping[str, np.ndarray]], out: RunOutputs, *,
                           runner: Callable, seeds: Sequence[int], n_bootstrap: int) -> str:
    """Call the survival evaluator and pass its rows through. Returns '' on success or a machine-readable reason if the
    evaluator produced no usable result (then nothing is written for the task and it is recorded in exclusions)."""
    task, tbl = plan.task, plan.table
    rep_a, rep_b = cfg.rep_names
    key = {rep_a: "full", rep_b: "eaf"}
    feats = {rep: np.stack([_mean_pool(s, embeddings[rep]) for s in tbl.slide_ids]) for rep in (rep_a, rep_b)}
    folds = [(np.flatnonzero(tbl.folds[:, i] == "train"), np.flatnonzero(tbl.folds[:, i] == "test")) for i in range(len(tbl.fold_columns))]
    res = runner(task.task_id, feats[rep_a], feats[rep_b], tbl.time.astype(float), tbl.event.astype(int), list(tbl.case_ids), folds,
                 seeds=list(seeds), n_bootstrap=n_bootstrap)
    try:
        pooled = {(r["representation"], r["metric"]): r for r in res["pooled"]}
        mof = {(r["representation"], r["metric"]): r for r in res["mean_over_folds"]}
        pdel = {r["metric"]: r for r in res["paired_deltas"]}
        skipped = list(res.get("skipped", []))
        if not pdel or not pooled:
            reasons = sorted({str(s.get("reason")) for s in skipped if s.get("scope") == "task"}) or ["survival_no_result"]
            out.provenance_tasks[task.task_id] = {"survival_skipped": skipped[:50]}
            return reasons[0]
        for a in res.get("split_audit", []):
            if a.get("case_overlap", 0) != 0 or not a.get("full_eaf_same_folds", True):
                raise SplitAuditError(f"{task.task_id}: survival evaluator reported case overlap / different folds: {a}")
        n_cases = int(next(iter(pdel.values()))["n_cases_covered"])
        counts = {"events": int(res["n_events_tested"]), "censored": int(res["n_cases_tested"]) - int(res["n_events_tested"])}
        for rep in (rep_a, rep_b):
            for m in SURVIVAL_METRICS:
                pr, mo = pooled[(key[rep], m)], mof.get((key[rep], m), {})
                out.task_results.append({
                    "dataset": task.dataset, "task": task.split_task, "family": task.family, "task_type": "survival",
                    "eligibility": plan.eligibility, "representation": rep, "metric": m, "metric_tier": METRIC_TIER[m],
                    "value_pooled": pr["mean_over_seeds"], "mean_over_folds": mo.get("mean", float("nan")),
                    "sd_over_folds": mo.get("sd_across_folds", float("nan")), "n_folds": mo.get("n_folds_used", 0),
                    "n_test_cases": n_cases, "n_test_samples": n_cases, "class_or_event_counts": _counts_json(counts)})
        for m in SURVIVAL_METRICS:
            p = pdel[m]
            va, vb = float(p["mean_full"]), float(p["mean_eaf"])
            row = paired_row(task, plan, m, va, vb, float(p["delta_mean"]), float(p["ci_low"]), float(p["ci_high"]), n_cases,
                             int(p["n_bootstrap_valid"]), int(p["n_bootstrap_invalid"]), {})
            row["invalid_reasons"] = _jsonable_reasons(p.get("invalid_reasons"))
            out.paired.append(row)
        tmap = {c: (tbl.time[i], tbl.event[i]) for i, c in enumerate(tbl.sample_ids)}
        for r in res["oof_risks"]:
            tm, ev = tmap[str(r["case_id"])]
            out.predictions.append({"dataset": task.dataset, "task": task.split_task, "representation": rep_a if r["representation"] == "full" else rep_b,
                                    "fold": f"seed{r['seed']}_fold_{r['fold']}", "sample_id": r["case_id"], "case_id": r["case_id"],
                                    "risk": repr(float(r["risk"])), "time": repr(float(tm)), "event": int(ev)})
    except (KeyError, TypeError) as exc:
        raise SurvivalContractError(f"{task.task_id}: run_survival_task result violates the contract: {type(exc).__name__}: {exc}") from exc
    out.split_audit += _split_audit_rows(plan, None, {}, True, True, official_split_used(plan))
    out.provenance_tasks[task.task_id] = {"survival_seeds": list(seeds), "seeds_used": res.get("seeds_used"), "n_folds": len(tbl.fold_columns),
                                          "metrics_backend": res.get("metrics_backend"), "survival_skipped_rows": len(skipped),
                                          "survival_skipped_head": skipped[:20], "survival_eligibility": res.get("eligibility"),
                                          "documented_deviations": res.get("documented_deviations")}
    return ""


def family_summary(paired_rows: Sequence[Mapping[str, Any]], plans: Sequence[TaskPlan]) -> list[dict[str, Any]]:
    """Per family: task counts and the macro-average of delta over PRIMARY tasks per metric. Descriptive only."""
    note = "descriptive macro over PRIMARY tasks only; tasks are not exchangeable; no p-values; no cross-family mean"
    rows = []
    for fam in sorted({p.task.family for p in plans}):
        fp = [p for p in plans if p.task.family == fam]
        n_prim = sum(1 for p in fp if p.ready and p.eligibility == ELIG_PRIMARY)
        n_sec = sum(1 for p in fp if p.ready and p.eligibility == ELIG_SECONDARY)
        n_exc = sum(1 for p in fp if not p.ready)
        base = {"family": fam, "n_tasks_primary": n_prim, "n_tasks_secondary_low_power": n_sec, "n_tasks_excluded": n_exc, "note": note}
        prim = [r for r in paired_rows if r["family"] == fam and r["eligibility"] == ELIG_PRIMARY]
        metrics = sorted({r["metric"] for r in prim}, key=lambda m: (METRIC_TIER[m] != "primary", m))
        if not metrics:
            rows.append({**base, "metric": "", "n_primary_tasks_in_macro": 0, "macro_mean_full": "", "macro_mean_eaf": "", "macro_mean_delta": "",
                         "delta_direction": ""})
        for m in metrics:
            rr = [r for r in prim if r["metric"] == m and np.isfinite(r["delta"])]
            rows.append({**base, "metric": m, "n_primary_tasks_in_macro": len(rr),
                         "macro_mean_full": float(np.mean([r["mean_full"] for r in rr])) if rr else "",
                         "macro_mean_eaf": float(np.mean([r["mean_eaf"] for r in rr])) if rr else "",
                         "macro_mean_delta": float(np.mean([r["delta"] for r in rr])) if rr else "",
                         "delta_direction": "lower_is_better" if m in LOWER_IS_BETTER else "higher_is_better"})
    return rows


# ------------------------------------------------------------------------------ run orchestration


def select_tasks(cfg: PanelConfig, tasks: Sequence[str] | None, families: Sequence[str] | None) -> list[PanelTask]:
    sel = list(cfg.tasks)
    if tasks:
        want = set(tasks)
        known = {t.task_id for t in cfg.tasks} | {t.split_task for t in cfg.tasks} | {t.registry_task_id for t in cfg.tasks}
        unknown = want - known
        if unknown:
            raise PanelError(f"unknown task(s) {sorted(unknown)}")
        sel = [t for t in sel if {t.task_id, t.split_task, t.registry_task_id} & want]
    if families:
        unknown = set(families) - {t.family for t in cfg.tasks}
        if unknown:
            raise PanelError(f"unknown family(ies) {sorted(unknown)}")
        sel = [t for t in sel if t.family in set(families)]
    return sel


def make_probe(res: Callable[[str, str], Path]) -> Callable[[str, str, str], bool]:
    def probe(rep: str, dataset: str, slide_id: str) -> bool:
        return embedding_available(res(rep, dataset), slide_id)
    return probe


def plan_all(cfg: PanelConfig, tasks: Sequence[PanelTask], data_root: Path, res: Callable[[str, str], Path], *,
             tasks_table: Mapping[str, Any] | None = None) -> list[TaskPlan]:
    tt = tasks_table if tasks_table is not None else _load_toml_table(TASKS_TOML, "tasks")
    probe = make_probe(res)
    return [plan_task(t, cfg, data_root, probe=probe, tasks_table=tt) for t in tasks]


def format_plan(plan: TaskPlan, cfg: PanelConfig) -> str:
    t, s, c = plan.task, plan.split, plan.cov
    lines = [f"{t.task_id}  [{t.family}] type={plan.task_type or t.expected_type} unit={t.sample_unit}"]
    if s is None:
        lines.append(f"   split: {plan.split_path} -> {plan.blocker}: {plan.detail}")
    else:
        sem = ("5-fold k-fold (each case tested once)" if s.semantics == "k_fold" else
               f"{len(s.fold_columns)} independent Monte-Carlo resamples (per-case mean over held-out folds)")
        nte = len({plan.table.case_ids[i] for i in np.flatnonzero(tested_mask(plan.table))}) if plan.table else "?"
        lines.append(f"   split: {s.semantics} [{sem}] slides={c['n_split_slides']} cases={c['n_split_cases']} unique_test_cases={nte} "
                     f"sha256={s.sha256[:12]}")
        lines.append(f"   counts ({'events' if t.is_survival else 'unique test cases per class'}): {_counts_json(plan.counts)} "
                     f"min={plan.minority_or_events} basis={plan.eligibility_basis}")
        lines.append(f"   coverage of labelled slides: {cfg.baseline}={c['full_n']}/{c['n_labeled']} ({c['full_frac']:.3f}) "
                     f"{cfg.representation}={c['eaf_n']}/{c['n_labeled']} ({c['eaf_frac']:.3f}) paired={c['paired_n']}")
        lines.append(f"   eligibility={plan.eligibility}")
    lines.append(f"   -> {'READY' if plan.ready else 'EXCLUDED: ' + plan.blocker}" + (f" ({plan.detail})" if plan.blocker else ""))
    for n in plan.notes:
        if "observed type" in n:
            lines.append(f"   note: {n}")
    return "\n".join(lines)


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for m in ("numpy", "sklearn", "pandas", "scipy"):
        try:
            out[m] = importlib.import_module(m).__version__
        except Exception:  # noqa: BLE001
            out[m] = "n/a"
    try:
        out["sksurv"] = importlib.import_module("sksurv").__version__
    except Exception:  # noqa: BLE001
        out["sksurv"] = "not installed"
    return out


def write_abort(out_dir: Path, exc: BaseException) -> None:
    eb.write_abort(out_dir, exc)


def execute_panel(cfg: PanelConfig, plans: Sequence[TaskPlan], *, out_dir: Path, data_root: Path, res: Callable[[str, str], Path],
                  n_bootstrap: int, seeds: Sequence[int], load_embedding: Callable[[Path, str], np.ndarray | None] = load_slide_embedding,
                  survival_runner: Callable | None = None, command: str = "", tasks_table: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Write everything into `out_dir` (already created, empty). RUN_COMPLETE.json LAST and only on success;
    RUN_ABORTED.json on ANY BaseException, then re-raise."""
    try:
        return _execute(cfg, plans, out_dir, data_root, res, n_bootstrap, seeds, load_embedding, survival_runner, command, tasks_table)
    except BaseException as exc:  # incl. SystemExit / KeyboardInterrupt
        write_abort(out_dir, exc)
        raise


def _execute(cfg, plans, out_dir, data_root, res, n_bootstrap, seeds, load_embedding, survival_runner, command, tasks_table):
    import time

    t0 = time.time()
    metrics_check = validate_metrics()
    out = RunOutputs()
    rep_a, rep_b = cfg.rep_names
    ds_toml = _load_toml_table(DATASETS_TOML, "datasets")
    planned_ids = [p.task.task_id for p in plans]
    planned_sha = hashlib.sha256(json.dumps(planned_ids).encode()).hexdigest()
    final_plans: list[TaskPlan] = []
    for plan in plans:
        t = plan.task
        if plan.ready and t.is_survival:
            if survival_runner is None:
                plan.blocker, plan.detail = R_SURV_MODULE, "src/wsi_pipeline/pathobench_survival.run_survival_task not importable"
        emb = {rep_a: {}, rep_b: {}}
        if plan.ready:
            # preload once; anything that fails to load is treated as missing and the plan is recomputed on what really loaded
            for rep in (rep_a, rep_b):
                d = res(rep, t.dataset)
                for s in plan.split.slide_ids:
                    if embedding_available(d, s):
                        e = load_embedding(d, s)
                        if e is not None:
                            emb[rep][s] = np.asarray(e, dtype=np.float32).reshape(-1)
            probe = lambda rep, ds, sid, _e=emb: sid in _e[rep]  # noqa: E731
            plan = plan_task(t, cfg, data_root, probe=probe, tasks_table=tasks_table if tasks_table is not None else _load_toml_table(TASKS_TOML, "tasks"))
            if plan.ready and t.is_survival and survival_runner is None:
                plan.blocker, plan.detail = R_SURV_MODULE, "src/wsi_pipeline/pathobench_survival.run_survival_task not importable"
        final_plans.append(plan)
        raw = (Path(data_root) / ds_toml.get(t.dataset, {}).get("raw_path", "__none__")).exists() if ds_toml.get(t.dataset, {}).get("raw_path") else False
        out.audit_rows.append(audit_row(plan, cfg, raw))
        out.manifest.append({"panel_id": cfg.panel_id, "dataset": t.dataset, "task": t.split_task, "family": t.family,
                             "task_type_expected": t.expected_type, "sample_unit": t.sample_unit, "split_path": str(plan.split_path),
                             "status": "run" if plan.ready else "excluded", "reason": plan.blocker})
        if not plan.ready:
            out.exclusions.append({"dataset": t.dataset, "task": t.split_task, "reason": plan.blocker, "detail": plan.detail})
            continue
        if t.is_survival:
            why = run_survival_task_rows(plan, cfg, emb, out, runner=survival_runner, seeds=seeds, n_bootstrap=n_bootstrap)
            if why:
                plan.blocker, plan.detail = why, "survival evaluator returned no usable result (see run_provenance task_provenance)"
                out.audit_rows[-1].update({"readiness": "excluded", "blocker": why})
                out.manifest[-1].update({"status": "excluded", "reason": why})
                out.exclusions.append({"dataset": t.dataset, "task": t.split_task, "reason": why, "detail": plan.detail})
                continue
        else:
            run_classification_task(plan, cfg, emb, out, n_bootstrap=n_bootstrap)
        out.executed.append(t.task_id)
        print(f"  done {t.task_id} ({time.time() - t0:.0f}s)", flush=True)
    ran = [p for p in final_plans if p.ready]
    if not ran:
        raise PanelError("no task ran (all excluded at run time)")
    split_ok = all(r["official_split_used"] and r["no_random_split"] for r in out.split_audit)
    audit_ok = all(r["passed"] for r in out.split_audit) and out.patient_pairing_ok
    fam = family_summary(out.paired, final_plans)
    eb.write_csv(out_dir / "panel_manifest.csv", MANIFEST_FIELDS, out.manifest)
    eb.write_csv(out_dir / "pathobench_audit.csv", AUDIT_FIELDS, out.audit_rows)
    eb.write_csv(out_dir / "split_audit.csv", SPLIT_AUDIT_FIELDS, out.split_audit)
    eb.write_csv(out_dir / "predictions.csv", PREDICTION_FIELDS, out.predictions)
    eb.write_csv(out_dir / "task_results.csv", TASK_RESULT_FIELDS, out.task_results)
    eb.write_csv(out_dir / "paired_deltas.csv", PAIRED_DELTA_FIELDS, out.paired)
    eb.write_csv(out_dir / "family_summary.csv", FAMILY_FIELDS, fam)
    eb.write_csv(out_dir / "exclusions.csv", EXCLUSION_FIELDS, out.exclusions)
    if not audit_ok:
        bad = [r for r in out.split_audit if not r["passed"]]
        raise SplitAuditError(f"split audit failed ({len(bad)} row(s)), e.g. {bad[0]['dataset']}/{bad[0]['task']} {bad[0]['fold']}")
    prov = {
        "schema": "eaf.pathobench_panel_run.v1", "panel_id": cfg.panel_id, "git_sha": eb.git_sha(), "command": command,
        "config_path": cfg.path, "config_sha256": cfg.config_sha256, "representation_a": rep_a, "representation_b": rep_b,
        "planned_task_ids": planned_ids, "planned_task_ids_sha256": planned_sha, "n_bootstrap": n_bootstrap,
        "bootstrap_seed": cfg.bootstrap_seed, "classification_seed": cfg.classification_seed, "survival_seeds": list(seeds),
        "bootstrap": "case-clustered, ONE shared case draw per replicate for Full and EAF (repeated_cv_bootstrap.draw_patient_weights), "
                     "percentile 2.5/97.5, delta = EAF - Full, replicates that lose a class recorded invalid",
        "aggregation_primary": "k_fold: pooled out-of-fold score per case; monte_carlo: per-case mean probability over held-out folds",
        "aggregation_secondary": "mean/sd over folds of per-fold metrics",
        "probe": {"kwargs": STRICT_LINEAR_PROBE_LOGREG_KWARGS, "preprocessing": STRICT_LINEAR_PROBE_PREPROCESSING,
                  "hyperparameters": "fixed a priori (official splits have no validation column)"},
        "eligibility": {"classification": [cfg.cls_min_excluded_below, cfg.cls_min_primary], "survival": [cfg.surv_min_excluded_below, cfg.surv_min_primary]},
        "min_cache_coverage": cfg.min_cache_coverage,
        "split_sha256": {p.task.task_id: (p.split.sha256 if p.split else None) for p in final_plans},
        "split_paths": {p.task.task_id: str(p.split_path) for p in final_plans},
        "cache_roots": {rep: {d: str(res(rep, d)) for d in sorted({p.task.dataset for p in final_plans})} for rep in (rep_a, rep_b)},
        "cache_coverage": {p.task.task_id: p.cov for p in final_plans},
        "checkpoint_sha256": {rep: eb.checkpoint_hashes(cfg.rep_registry_id.get(rep) or None) for rep in (rep_a, rep_b)},
        "task_provenance": out.provenance_tasks, "metrics_self_check": metrics_check, "library_versions": _versions(),
        "panel_notes": ["no grading task exists in the official PathoBench split set of this panel's datasets",
                        "CPTAC / DHMC / PANDA are not part of this tranche",
                        "tasks are not exchangeable: family_summary is descriptive only"],
        "n_tasks_run": len(ran), "n_tasks_excluded": len(final_plans) - len(ran), "timing_s": round(time.time() - t0, 1),
        "utc": datetime.now(timezone.utc).isoformat()}
    (out_dir / "run_provenance.json").write_text(json.dumps(prov, indent=2, default=str))
    complete = {"status": "complete", "completed_utc": datetime.now(timezone.utc).isoformat(), "panel_id": cfg.panel_id, "audit_ok": audit_ok,
                "patient_pairing_ok": out.patient_pairing_ok, "official_split_ok": split_ok, "metrics_validated": bool(metrics_check["validated"]),
                "n_tasks_run": len(ran), "n_tasks_excluded": len(final_plans) - len(ran), "representation": rep_b, "baseline": rep_a,
                "seeds": list(seeds), "n_bootstrap": n_bootstrap}
    (out_dir / "RUN_COMPLETE.json").write_text(json.dumps(complete, indent=2))      # LAST
    return complete


def new_run_dir(out_base: Path, cfg: PanelConfig, timestamp: str | None = None) -> Path:
    ts = timestamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return eb.new_run_dir(Path(out_base), cfg.panel_id, f"full_vs_{cfg.representation}", ts)


def default_out_base(data_root: Path) -> Path:
    return Path(data_root) / RESULT_SUBPATH
