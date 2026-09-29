"""TCGA classification benchmark `tcga_wsi_v1`: Full vs EAF on identical slides/splits.

TCGA is downstream evaluation only -- nothing here trains or selects an EAF
model. Per-sample predictions feed the existing patient-clustered paired
bootstrap (`paired_comparison.paired_delta_metric_patient_clustered`); no
bootstrap logic is duplicated.
"""
from __future__ import annotations

import csv
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from src.wsi_pipeline.paired_comparison import (
    PairedComparisonError, SlidePrediction, paired_delta_metric_patient_clustered,
)

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "registry" / "tcga_benchmark.toml"

PREDICTION_FIELDS = (
    "task_id", "family", "cohort", "representation", "seed", "fold",
    "slide_id", "patient_id", "y_true", "y_score",
)
METRIC_FIELDS = ("task_id", "family", "cohort", "representation", "seed", "metric", "value", "n_slides", "n_patients", "n_positive")
DELTA_FIELDS = (
    "task_id", "family", "representation_a", "representation_b", "seed", "metric", "value_a", "value_b",
    "delta", "ci_low", "ci_high", "n_slides", "n_patients", "n_bootstrap_valid", "n_bootstrap_skipped",
)
FAMILY_FIELDS = (
    "family", "representation_a", "representation_b", "metric", "n_tasks", "mean_delta", "std_delta",
    "n_tasks_delta_positive", "n_tasks_ci_excludes_zero", "n_tasks_skipped",
)
COVERAGE_FIELDS = (
    "task_id", "family", "representation_a", "representation_b", "n_labeled", "n_with_a", "n_with_b", "n_paired",
    "n_dropped_a_only", "n_dropped_b_only", "n_patients", "status", "reason",
)
DELTA_METRICS = ("auroc", "auprc", "balanced_accuracy", "macro_f1")


class TcgaBenchmarkError(ValueError):
    pass


class PatientLeakageError(TcgaBenchmarkError):
    pass


# --------------------------------------------------------------------- config


@dataclass(frozen=True)
class TcgaTask:
    task_id: str          # <task>__<unit>
    task: str
    unit: str
    family: str
    label_file: str
    cohorts: tuple[str, ...]

    @property
    def cohort(self) -> str:
        return "+".join(self.cohorts)


@dataclass(frozen=True)
class Exclusion:
    task_id: str
    family: str
    reason: str


@dataclass(frozen=True)
class RepresentationCache:
    name: str
    cache_subdir: str
    registry_id: str | None = None
    role: str = ""


@dataclass(frozen=True)
class TcgaBenchmarkConfig:
    benchmark_id: str
    labels_subdir: str
    cache_key: str
    defaults: dict[str, Any]
    families: tuple[str, ...]
    representations: dict[str, RepresentationCache]
    tasks: tuple[TcgaTask, ...]
    static_exclusions: tuple[Exclusion, ...]
    tcga_used_for_training: bool = False


def load_tcga_benchmark(path: Path | None = None) -> TcgaBenchmarkConfig:
    data = tomllib.loads(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    if int(data.get("version", 0)) != 1:
        raise TcgaBenchmarkError("unsupported tcga_benchmark.toml version")
    bench = data["benchmark"]
    if bench.get("tcga_used_for_training", False):
        raise TcgaBenchmarkError("TCGA must never be used for EAF training")
    families = tuple(data.get("families", {}))
    reps = {n: RepresentationCache(n, r["cache_subdir"], r.get("registry_id"), r.get("role", ""))
            for n, r in data.get("representations", {}).items()}
    tasks: list[TcgaTask] = []
    for name, t in data["tasks"].items():
        if t["family"] not in families:
            raise TcgaBenchmarkError(f"task {name!r}: unknown family {t['family']!r}")
        for unit in t["units"]:
            tasks.append(TcgaTask(f"{name}__{unit['id']}", name, unit["id"], t["family"], t["label_file"], tuple(unit["cohorts"])))
    ids = [t.task_id for t in tasks]
    if len(ids) != len(set(ids)):
        raise TcgaBenchmarkError("duplicate task_id in tcga_benchmark.toml")
    excl = tuple(
        Exclusion(f"{e['task']}__{e['unit']}", data["tasks"][e["task"]]["family"], e["reason"])
        for e in data.get("excluded", [])
    )
    return TcgaBenchmarkConfig(
        benchmark_id=bench["benchmark_id"], labels_subdir=bench["labels_subdir"], cache_key=bench["cache_key"],
        defaults=dict(data.get("defaults", {})), families=families, representations=reps,
        tasks=tuple(tasks), static_exclusions=excl,
    )


def split_task_availability(
    config: TcgaBenchmarkConfig, labels_root: Path, only: Iterable[str] | None = None,
) -> tuple[list[TcgaTask], list[Exclusion]]:
    """Tasks whose label files all exist on disk vs explicit exclusions."""
    excluded_ids = {e.task_id: e for e in config.static_exclusions}
    usable: list[TcgaTask] = []
    excluded: list[Exclusion] = []
    want = set(only) if only else None
    for t in config.tasks:
        if want is not None and t.task_id not in want and t.task not in want:
            continue
        if t.task_id in excluded_ids:
            excluded.append(excluded_ids[t.task_id])
            continue
        missing = [c for c in t.cohorts if not (labels_root / c / "labels" / f"{t.label_file}.csv").is_file()]
        if missing:
            excluded.append(Exclusion(t.task_id, t.family, f"labels_missing: {t.label_file}.csv absent for {missing}"))
            continue
        usable.append(t)
    known = {t.task_id for t in config.tasks}
    for e in config.static_exclusions:  # exclusions for units not listed as tasks
        if e.task_id not in known and (want is None or e.task_id.split("__")[0] in want or e.task_id in want):
            excluded.append(e)
    return usable, excluded


# ------------------------------------------------------------------ data I/O


def patient_id_of_slide(slide_id: str) -> str:
    """TCGA barcode -> patient (TCGA-XX-XXXX)."""
    parts = slide_id.split("-")
    if not slide_id.startswith("TCGA-") or len(parts) < 3:
        raise TcgaBenchmarkError(f"not a TCGA slide barcode: {slide_id!r}")
    return "-".join(parts[:3])


def read_task_labels(task: TcgaTask, labels_root: Path) -> list[tuple[str, str, int]]:
    """[(cohort, slide_id, label)] pooled over the task's cohorts."""
    rows: list[tuple[str, str, int]] = []
    for cohort in task.cohorts:
        path = labels_root / cohort / "labels" / f"{task.label_file}.csv"
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or {"slide_id", "label"} - set(reader.fieldnames):
                raise TcgaBenchmarkError(f"{path} must have columns slide_id,label")
            for r in reader:
                if r["slide_id"] and r["label"] not in (None, ""):
                    rows.append((cohort, r["slide_id"], int(float(r["label"]))))
    return rows


def resolve_representation_dirs(
    config: TcgaBenchmarkConfig, representation: str, cache_root: Path,
    overrides: Mapping[str, Path] | None = None,
) -> Callable[[str], Path]:
    """Return cohort -> cache dir. `overrides` may be {cohort: path} or, under
    key '*', a base dir containing one subdir per cohort."""
    if representation not in config.representations:
        raise TcgaBenchmarkError(f"unknown representation {representation!r}; known: {sorted(config.representations)}")
    rep = config.representations[representation]
    base = cache_root / "wsi_eaf" / config.cache_key / rep.cache_subdir
    ov = dict(overrides or {})

    def resolve(cohort: str) -> Path:
        if cohort in ov:
            return Path(ov[cohort])
        if "*" in ov:
            return Path(ov["*"]) / cohort
        return base / cohort
    return resolve


def _slide_path(cohort_dir: Path, slide_id: str) -> Path | None:
    for suffix in (".npyd", ".h5"):
        p = cohort_dir / f"{slide_id}{suffix}"
        if p.exists():
            return p
    return None


def slide_available(cohort_dir: Path, slide_id: str) -> bool:
    return _slide_path(cohort_dir, slide_id) is not None


def load_slide_embedding(cohort_dir: Path, slide_id: str) -> np.ndarray | None:
    path = _slide_path(cohort_dir, slide_id)
    if path is None:
        return None
    from src.wsi_pipeline.io import read_wsi_output_record

    try:
        rec = read_wsi_output_record(path)
    except Exception:
        return None  # incomplete/corrupt file counts as missing
    return np.asarray(rec.slide_embedding, dtype=np.float32).reshape(-1)


# -------------------------------------------------------------------- pairing


@dataclass(frozen=True)
class PairedSlides:
    slide_keys: list[tuple[str, str]]       # (cohort, slide_id)
    labels: np.ndarray
    patients: np.ndarray
    n_labeled: int
    n_with_a: int
    n_with_b: int
    dropped_a_only: list[str]
    dropped_b_only: list[str]


def pair_slides(
    labeled: list[tuple[str, str, int]], has_a: Callable[[str, str], bool], has_b: Callable[[str, str], bool],
) -> PairedSlides:
    """Intersect labeled slides having an embedding under BOTH representations;
    the dropped-on-one-side slides are reported, never silently used."""
    keep, a_only, b_only, n_a, n_b = [], [], [], 0, 0
    seen: set[tuple[str, str]] = set()
    for cohort, sid, y in labeled:
        if (cohort, sid) in seen:
            continue
        seen.add((cohort, sid))
        a, b = has_a(cohort, sid), has_b(cohort, sid)
        n_a += a
        n_b += b
        if a and b:
            keep.append((cohort, sid, y))
        elif a:
            a_only.append(sid)
        elif b:
            b_only.append(sid)
    return PairedSlides(
        slide_keys=[(c, s) for c, s, _ in keep],
        labels=np.array([y for _, _, y in keep], dtype=int),
        patients=np.array([patient_id_of_slide(s) for _, s, _ in keep], dtype=object),
        n_labeled=len(seen), n_with_a=n_a, n_with_b=n_b, dropped_a_only=a_only, dropped_b_only=b_only,
    )


def check_class_counts(y: np.ndarray, groups: np.ndarray, *, min_patients_per_class: int, min_slides: int, n_folds: int) -> str | None:
    """None if usable, else an explicit skip reason."""
    if len(y) < min_slides:
        return f"insufficient_slides: {len(y)} < min_slides={min_slides}"
    classes = np.unique(y)
    if len(classes) < 2:
        return f"single_class: only label {classes.tolist()} present"
    per_class = {int(c): len(set(groups[y == c])) for c in classes}
    need = max(min_patients_per_class, n_folds)
    low = {c: n for c, n in per_class.items() if n < need}
    if low:
        return f"insufficient_class_counts: patients per class {per_class}, need >= {need} (n_folds={n_folds}, min_patients_per_class={min_patients_per_class})"
    return None


# ---------------------------------------------------------------------- folds


def make_group_folds(y: np.ndarray, groups: np.ndarray, *, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    from sklearn.model_selection import StratifiedGroupKFold

    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = list(splitter.split(np.zeros(len(y)), y, groups))
    assert_no_patient_leakage(folds, groups)
    return folds


def assert_no_patient_leakage(folds: list[tuple[np.ndarray, np.ndarray]], groups: np.ndarray) -> None:
    """Hard error if any patient is in both train and test of a fold, or is
    tested in more than one fold."""
    tested: dict[Any, int] = {}
    for k, (tr, te) in enumerate(folds):
        overlap = set(groups[tr]) & set(groups[te])
        if overlap:
            raise PatientLeakageError(f"fold {k}: {len(overlap)} patient(s) in both train and test, e.g. {sorted(overlap)[:5]}")
        for p in set(groups[te]):
            if p in tested and tested[p] != k:
                raise PatientLeakageError(f"patient {p!r} is in the test set of folds {tested[p]} and {k}")
            tested[p] = k


# ------------------------------------------------------------------- training


def _fit_predict_logreg(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression

    # Same hyperparameters as evaluate_wsi_downstream.STRICT_LINEAR_PROBE_LOGREG_KWARGS
    # (that script is not importable as a module; keep in sync).
    clf = LogisticRegression(random_state=seed, max_iter=2000, class_weight="balanced", solver="lbfgs", C=1.0)
    clf.fit(X_tr, y_tr)
    return clf.predict_proba(X_te)[:, 1]


def cross_validated_scores(
    X: np.ndarray, y: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]], *, seed: int,
    fit_predict: Callable[[np.ndarray, np.ndarray, np.ndarray, int], np.ndarray] = _fit_predict_logreg,
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold scores (each slide scored exactly once) and fold index."""
    scores = np.full(len(y), np.nan)
    fold_ix = np.full(len(y), -1, dtype=int)
    for k, (tr, te) in enumerate(folds):
        scores[te] = fit_predict(X[tr], y[tr], X[te], seed)
        fold_ix[te] = k
    if np.isnan(scores).any():
        raise TcgaBenchmarkError("some slides were never in a test fold")
    return scores, fold_ix


def prediction_rows(
    task: TcgaTask, representation: str, seed: int, paired: PairedSlides, scores: np.ndarray, fold_ix: np.ndarray,
) -> list[dict[str, Any]]:
    return [
        {"task_id": task.task_id, "family": task.family, "cohort": paired.slide_keys[i][0],
         "representation": representation, "seed": seed, "fold": int(fold_ix[i]),
         "slide_id": paired.slide_keys[i][1], "patient_id": str(paired.patients[i]),
         "y_true": int(paired.labels[i]), "y_score": float(scores[i])}
        for i in range(len(scores))
    ]


# -------------------------------------------------------------------- metrics


def compute_metrics(y: np.ndarray, score: np.ndarray, patients: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score

    pred = (score >= 0.5).astype(int)
    return {
        "auroc": float(roc_auc_score(y, score)),
        "auprc": float(average_precision_score(y, score)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "prevalence": float(np.mean(y)),
    }


def metric_rows_from_predictions(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """metrics_long rows, grouped by (task, representation, seed), from per-sample predictions."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["task_id"], r["representation"], r["seed"]), []).append(r)
    out = []
    for (task_id, rep, seed), rs in groups.items():
        y = np.array([r["y_true"] for r in rs])
        s = np.array([r["y_score"] for r in rs])
        pats = np.array([r["patient_id"] for r in rs])
        for metric, value in compute_metrics(y, s, pats).items():
            out.append({"task_id": task_id, "family": rs[0]["family"], "cohort": "+".join(sorted({r["cohort"] for r in rs})),
                        "representation": rep, "seed": seed, "metric": metric, "value": value,
                        "n_slides": len(rs), "n_patients": len(set(pats)), "n_positive": int(y.sum())})
    return out


def paired_delta_rows(
    rows: list[dict[str, Any]], rep_a: str, rep_b: str, *, n_bootstrap: int = 2000, bootstrap_seed: int = 42,
) -> list[dict[str, Any]]:
    """delta = metric(rep_b) - metric(rep_a) with patient-clustered bootstrap CI
    (reuses paired_delta_metric_patient_clustered) from per-sample predictions."""
    by: dict[tuple, dict[str, dict[str, dict]]] = {}
    for r in rows:
        if r["representation"] in (rep_a, rep_b):
            by.setdefault((r["task_id"], r["seed"]), {}).setdefault(r["representation"], {})[r["slide_id"]] = r
    out = []
    for (task_id, seed), reps in sorted(by.items()):
        if rep_a not in reps or rep_b not in reps:
            raise PairedComparisonError(f"{task_id}: predictions missing for {rep_a if rep_a not in reps else rep_b}")
        a, b = reps[rep_a], reps[rep_b]
        if set(a) != set(b):
            raise PairedComparisonError(f"{task_id}: {rep_a} and {rep_b} were not evaluated on identical slides")
        preds = []
        for sid in sorted(a):
            ra, rb = a[sid], b[sid]
            if (ra["fold"], ra["y_true"], ra["patient_id"]) != (rb["fold"], rb["y_true"], rb["patient_id"]):
                raise PairedComparisonError(f"{task_id}: fold/label/patient mismatch for slide {sid!r}")
            preds.append(SlidePrediction(sid, ra["patient_id"], int(ra["y_true"]), float(ra["y_score"]), float(rb["y_score"])))
        n_pat = len({p.patient_id for p in preds})
        for metric in DELTA_METRICS:
            res = paired_delta_metric_patient_clustered(preds, metric=metric, n_bootstrap=n_bootstrap, seed=bootstrap_seed)
            out.append({"task_id": task_id, "family": a[next(iter(a))]["family"], "representation_a": rep_a, "representation_b": rep_b,
                        "seed": seed, "metric": metric, "value_a": res.value_a, "value_b": res.value_b, "delta": res.delta,
                        "ci_low": res.ci_low, "ci_high": res.ci_high, "n_slides": len(preds), "n_patients": n_pat,
                        "n_bootstrap_valid": res.n_valid, "n_bootstrap_skipped": res.n_skipped})
    return out


def family_summary_rows(
    delta_rows: list[dict[str, Any]], families: Iterable[str], skipped: list[Exclusion | dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Per-family mean delta over tasks (each task first averaged over seeds).
    Never a single flat mean across families."""
    skipped_by_family: dict[str, int] = {}
    for s in skipped:
        fam = s["family"] if isinstance(s, dict) else s.family
        skipped_by_family[fam] = skipped_by_family.get(fam, 0) + 1
    keyed: dict[tuple, dict[str, list[dict]]] = {}
    for r in delta_rows:
        keyed.setdefault((r["family"], r["representation_a"], r["representation_b"], r["metric"]), {}).setdefault(r["task_id"], []).append(r)
    out = []
    for (fam, ra, rb, metric), tasks in sorted(keyed.items()):
        per_task = [float(np.mean([x["delta"] for x in rs])) for rs in tasks.values()]
        excl0 = 0
        for rs in tasks.values():
            lo, hi = float(np.mean([x["ci_low"] for x in rs])), float(np.mean([x["ci_high"] for x in rs]))
            excl0 += int(np.isfinite(lo) and (lo > 0 or hi < 0))
        out.append({"family": fam, "representation_a": ra, "representation_b": rb, "metric": metric,
                    "n_tasks": len(per_task), "mean_delta": float(np.mean(per_task)),
                    "std_delta": float(np.std(per_task, ddof=1)) if len(per_task) > 1 else float("nan"),
                    "n_tasks_delta_positive": int(sum(d > 0 for d in per_task)),
                    "n_tasks_ci_excludes_zero": excl0, "n_tasks_skipped": skipped_by_family.get(fam, 0)})
    return out


# --------------------------------------------------------------------- output


def new_result_dir(root: Path, benchmark_id: str, tag: str, timestamp: str) -> Path:
    """results/wsi_evaluation/tcga_classification/<benchmark>/<timestamp>__<tag>/ ;
    exist_ok=False so an existing run is never overwritten."""
    d = root / "results" / "wsi_evaluation" / "tcga_classification" / benchmark_id / f"{timestamp}__{tag}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
