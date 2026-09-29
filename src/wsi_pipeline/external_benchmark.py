"""External validation benchmark `external_v1_paper`: TCGA train ONLY -> CPTAC test ONLY.

Full (CONCH v1.5 + full TITAN) vs frozen EAF slide embeddings on IDENTICAL TCGA
train patients/slides/folds/labels and IDENTICAL CPTAC test slides.

CPTAC is used for INFERENCE ONLY: never for training, early stopping, feature
scaling, model selection, hyper-parameters or task inclusion. Task inclusion is
decided from `configs/registry/external_benchmark.toml` (hashed) and from label
counts, never from any performance number.

Primary protocol (classifier="mlp", EAGLE-style, head code reused from
scripts/evaluation/evaluate_wsi_downstream.py): 5 patient-grouped folds over the
TCGA train pool; per fold a StandardScaler fit on the fold-train part ONLY, the
held-out TCGA fold is the validation set for early stopping (best val loss), 5
models; each model scores CPTAC once; the 5 probabilities are averaged and ONE
metric set is computed on CPTAC. The whole pipeline is repeated for several head
seeds (fold split + init). Secondary/sensitivity (classifier="logreg"): strict
linear probe (train-only scaler + balanced logistic regression on the pooled TCGA
train set, scored once on CPTAC).

Paired uncertainty, TASK level: `repeated_cv_bootstrap.paired_delta_repeated_cv_patient_clustered`
with ONE shared CPTAC patient (case) resample per replicate, delta averaged over seeds (paired_deltas.csv).
Macro / biological-group summaries (macro_summary.csv): JOINT cohort-patient bootstrap
(`repeated_cv_bootstrap.joint_cohort_patient_bootstrap`): per replicate ONE patient resample per test
cohort shared by all tasks of that cohort (tasks share CPTAC patients), by Full/EAF, by all seeds and both
classifiers; task deltas of the same draw are averaged into the macro / group macro; percentile CI.
Replicates where any task resample has a single class are dropped whole (fallback to per-replicate mean
over valid tasks only if >5% would be dropped); n_bootstrap_valid / n_bootstrap_dropped are reported.

macro_summary.csv definition (descriptive, no p-values):
  macro_type=per_task_equal: each TASK gets weight 1 (groups with more tasks weigh more).
  scope=per_group_equal  : each `biological_group` gets weight 1 (mean of its tasks' deltas
                           first), so a multi-task group (e.g. LUAD x3) is not upweighted.
  scope=group_detail     : the per-group mean itself, one row per biological_group.
"""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from src.wsi_pipeline.paired_comparison import PairedComparisonError
from src.wsi_pipeline.repeated_cv_bootstrap import (
    JointTaskInput, joint_cohort_patient_bootstrap, paired_delta_repeated_cv_patient_clustered, weighted_metrics,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "registry" / "external_benchmark.toml"
REPRESENTATIONS_TOML = REPO_ROOT / "configs" / "registry" / "representations.toml"
RESULT_SUBPATH = Path("results") / "wsi_evaluation" / "tcga_cptac_external"

METRICS = ("auroc", "auprc", "balanced_accuracy", "macro_f1")
METRIC_TIER = {"auroc": "primary", "auprc": "primary", "balanced_accuracy": "secondary", "macro_f1": "secondary"}
FINAL_FOLD_LABELS = ("ensemble", "single")   # rows that are scored; other folds are diagnostic
VALID_EQUIVALENCE = ("pending_audit", "verified_equivalent", "partially_equivalent", "uncertain", "not_equivalent")
VALID_LABEL_SOURCES = ("standard", "cptac_harmonized")
VALID_STATUS = ("candidate", "included", "excluded")

# Duplicate of evaluate_wsi_downstream.STRICT_LINEAR_PROBE_LOGREG_KWARGS (scripts/ is not
# a package); a unit test asserts they stay identical.
LOGREG_KWARGS: dict = {"max_iter": 2000, "class_weight": "balanced", "solver": "lbfgs", "C": 1.0}

PREDICTION_FIELDS = ("task_id", "classifier", "seed", "fold_or_ensemble", "representation", "slide_id", "patient_id", "y_true", "y_score")
TASK_RESULT_FIELDS = (
    "task_id", "train_cohorts", "test_cohort", "classifier", "representation", "metric", "metric_tier", "mean_over_seeds",
    "sd_across_seeds", "n_seeds", "n_train_patients", "n_test_patients", "n_test_slides", "train_prevalence", "test_prevalence",
    "label_equivalence", "equivalence_caveat", "tcga_label_source")
PAIRED_DELTA_FIELDS = (
    "task_id", "train_cohorts", "test_cohort", "classifier", "representation_a", "representation_b", "metric", "metric_tier",
    "mean_a", "mean_b", "delta_mean", "sd_delta_across_seeds", "ci_low", "ci_high", "n_seeds", "n_test_patients",
    "n_test_slides", "n_bootstrap", "label_equivalence", "equivalence_caveat", "tcga_label_source")
EXCLUSION_FIELDS = ("task_id", "reason", "label_equivalence", "equivalence_caveat", "tcga_label_source")
AUDIT_FIELDS = ("task_id", "classifier", "seed", "fold", "check", "passed", "detail")
COVERAGE_FIELDS = (
    "task_id", "side", "cohorts", "representation_a", "representation_b", "n_labeled", "n_with_a", "n_with_b", "n_paired",
    "n_patients_paired", "n_pos_patients_paired", "n_neg_patients_paired", "coverage_a", "coverage_b", "status", "reason")
MACRO_FIELDS = (
    "classifier", "metric", "metric_tier", "macro_type", "biological_group", "n_tasks", "n_groups", "mean_a", "mean_b",
    "delta_mean", "ci_low", "ci_high", "n_tasks_delta_positive", "weighting", "ci_method",
    "n_bootstrap_requested", "n_bootstrap_valid", "n_bootstrap_dropped", "n_bootstrap_any_task_invalid", "drop_rule",
    "bootstrap_joint_ok")


class ExternalBenchmarkError(ValueError):
    pass


class ExternalAuditError(ExternalBenchmarkError):
    pass


class ExternalPairingError(PairedComparisonError):
    pass


# ------------------------------------------------------------ canonical names

_ALIASES = {
    "msi_h": "msi_status", "msi_high": "msi_status", "msi": "msi_status", "msi_status": "msi_status",
}


def canonical_task_name(name: str) -> str:
    """Corrected `evaluate_wsi_downstream.canonical_task_name`.

    Case/separator/`.csv`-insensitive: `KRAS_mutation`, `kras_mutation`, `kras-mutation`,
    `KRAS_mutation.csv` -> `kras_mutation`; `MSI_H`, `MSI-H`, `msi_status` -> `msi_status`.
    Different biomarkers never collide (kras != braf, msi_status != tp53_mutation).
    """
    s = str(name).strip().lower()
    if s.endswith(".csv"):
        s = s[:-4]
    s = re.sub(r"[\s\-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return _ALIASES.get(s, s)


def canonical_match(tcga_name: str, cptac_name: str) -> bool:
    return canonical_task_name(tcga_name) == canonical_task_name(cptac_name)


# ------------------------------------------------------------------- config


@dataclass(frozen=True)
class ExternalTask:
    task_id: str
    biological_group: str
    train_cohorts: tuple[str, ...]
    test_cohort: str
    canonical_task: str
    tcga_label_column: str
    cptac_label_column: str
    positive_class: str
    tcga_positive_label: int
    cptac_positive_label: int
    pooling_rationale: str
    label_equivalence: str
    status: str
    exclude_reason: str
    equivalence_caveat: str = ""
    tcga_label_source: str = "standard"
    equivalence_notes: str = ""

    @property
    def train_cohorts_str(self) -> str:
        return "+".join(self.train_cohorts)


@dataclass(frozen=True)
class RepresentationSpec:
    name: str
    cache_subdir: str
    registry_id: str | None = None
    role: str = ""


@dataclass(frozen=True)
class ExternalConfig:
    benchmark_id: str
    primary_classifier: str
    classifiers: tuple[str, ...]
    n_folds: int
    seeds: tuple[int, ...]
    n_bootstrap: int
    bootstrap_seed: int
    labels_subdir: str
    harmonized_labels_subdir: str
    train_cache_key: str
    test_cache_key: str
    cptac_manifest_subdir: str
    min_minority_train: int
    min_minority_test: int
    min_cache_coverage: float
    representations: dict[str, RepresentationSpec]
    tasks: tuple[ExternalTask, ...]
    config_sha256: str
    path: str = ""


def load_config(path: Path | None = None) -> ExternalConfig:
    p = Path(path or DEFAULT_CONFIG)
    raw = p.read_bytes()
    data = tomllib.loads(raw.decode("utf-8"))
    if int(data.get("version", 0)) != 1:
        raise ExternalBenchmarkError("unsupported external_benchmark.toml version")
    b, inc = data["benchmark"], data["inclusion"]
    tasks: list[ExternalTask] = []
    for t in data.get("tasks", []):
        task = ExternalTask(
            task_id=t["task_id"], biological_group=t["biological_group"], train_cohorts=tuple(t["train_cohorts"]),
            test_cohort=t["test_cohort"], canonical_task=t["canonical_task"], tcga_label_column=t["tcga_label_column"],
            cptac_label_column=t["cptac_label_column"], positive_class=t["positive_class"],
            tcga_positive_label=int(t["tcga_positive_label"]), cptac_positive_label=int(t["cptac_positive_label"]),
            pooling_rationale=t.get("pooling_rationale", ""), label_equivalence=t["label_equivalence"],
            status=t["status"], exclude_reason=t.get("exclude_reason", ""),
            equivalence_caveat=t.get("equivalence_caveat", ""), tcga_label_source=t.get("tcga_label_source", "standard"),
            equivalence_notes=t.get("equivalence_notes", ""))
        _validate_task(task)
        tasks.append(task)
    ids = [t.task_id for t in tasks]
    if len(ids) != len(set(ids)):
        raise ExternalBenchmarkError("duplicate task_id in external_benchmark.toml")
    reps = {n: RepresentationSpec(n, r["cache_subdir"], r.get("registry_id"), r.get("role", ""))
            for n, r in data.get("representations", {}).items()}
    if b.get("primary_classifier") != "mlp":
        raise ExternalBenchmarkError("primary_classifier must be 'mlp'")
    return ExternalConfig(
        benchmark_id=b["benchmark_id"], primary_classifier=b["primary_classifier"], classifiers=tuple(b["classifiers"]),
        n_folds=int(b["n_folds"]), seeds=tuple(int(s) for s in b["seeds"]), n_bootstrap=int(b["n_bootstrap"]),
        bootstrap_seed=int(b["bootstrap_seed"]), labels_subdir=b["labels_subdir"],
        harmonized_labels_subdir=b.get("harmonized_labels_subdir", "datasets/downstream/wsi_level/tcga_v1_cptac_harmonized"), train_cache_key=b["train_cache_key"],
        test_cache_key=b["test_cache_key"], cptac_manifest_subdir=b["cptac_manifest_subdir"],
        min_minority_train=int(inc["min_minority_patients_train"]), min_minority_test=int(inc["min_minority_patients_test"]),
        min_cache_coverage=float(inc["min_cache_coverage"]), representations=reps, tasks=tuple(tasks),
        config_sha256=hashlib.sha256(raw).hexdigest(), path=str(p))


def apply_label_source(cfg: ExternalConfig, source: str | None) -> ExternalConfig:
    """Override the frozen per-task `tcga_label_source` for ALL tasks (CLI `--tcga-label-source`); None keeps the config."""
    if source is None:
        return cfg
    if source not in VALID_LABEL_SOURCES:
        raise ExternalBenchmarkError(f"tcga_label_source must be one of {VALID_LABEL_SOURCES}, got {source!r}")
    return dataclasses.replace(cfg, tasks=tuple(dataclasses.replace(t, tcga_label_source=source) for t in cfg.tasks))


def harmonized_provenance_path(harmonized_root: Path) -> Path:
    return Path(harmonized_root) / "harmonization_provenance.json"


def harmonized_provenance_sha(harmonized_root: Path) -> str | None:
    p = harmonized_provenance_path(harmonized_root)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def _validate_task(t: ExternalTask) -> None:
    if not (canonical_match(t.tcga_label_column, t.cptac_label_column)
            and canonical_task_name(t.tcga_label_column) == canonical_task_name(t.canonical_task)):
        raise ExternalBenchmarkError(
            f"{t.task_id}: TCGA column {t.tcga_label_column!r} / CPTAC column {t.cptac_label_column!r} do not "
            f"canonicalize to {t.canonical_task!r}")
    if not t.train_cohorts or any(not c.startswith("TCGA-") for c in t.train_cohorts):
        raise ExternalBenchmarkError(f"{t.task_id}: train cohorts must be TCGA-* only, got {t.train_cohorts}")
    if not t.test_cohort.startswith("CPTAC-"):
        raise ExternalBenchmarkError(f"{t.task_id}: test cohort must be CPTAC-*, got {t.test_cohort!r}")
    if t.label_equivalence not in VALID_EQUIVALENCE:
        raise ExternalBenchmarkError(f"{t.task_id}: label_equivalence must be one of {VALID_EQUIVALENCE}")
    if t.status not in VALID_STATUS:
        raise ExternalBenchmarkError(f"{t.task_id}: status must be one of {VALID_STATUS}")
    if t.tcga_label_source not in VALID_LABEL_SOURCES:
        raise ExternalBenchmarkError(f"{t.task_id}: tcga_label_source must be one of {VALID_LABEL_SOURCES}")
    if t.label_equivalence in ("uncertain", "partially_equivalent") and not t.equivalence_caveat.strip():
        raise ExternalBenchmarkError(f"{t.task_id}: label_equivalence={t.label_equivalence} requires a non-empty equivalence_caveat")
    if t.status == "excluded" and not t.exclude_reason.strip():
        raise ExternalBenchmarkError(f"{t.task_id}: status=excluded requires a non-empty exclude_reason")


# ------------------------------------------------------------------ label I/O


def patient_of_tcga_slide(slide_id: str) -> str:
    parts = slide_id.split("-")
    if not slide_id.startswith("TCGA-") or len(parts) < 3:
        raise ExternalBenchmarkError(f"not a TCGA slide barcode: {slide_id!r}")
    return "-".join(parts[:3])


def read_label_file(path: Path) -> tuple[dict[str, int], dict[str, str]]:
    """({slide_id: raw int label}, {slide_id: patient_id}) from a `slide_id,label[,patient_id]` CSV."""
    labels: dict[str, int] = {}
    pats: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or {"slide_id", "label"} - set(reader.fieldnames):
            raise ExternalBenchmarkError(f"{path} must have columns slide_id,label")
        for r in reader:
            if not r["slide_id"] or r["label"] in (None, ""):
                continue
            y = int(float(r["label"]))
            if r["slide_id"] in labels and labels[r["slide_id"]] != y:
                raise ExternalBenchmarkError(f"{path}: conflicting labels for slide {r['slide_id']!r}")
            labels[r["slide_id"]] = y
            if r.get("patient_id"):
                pats[r["slide_id"]] = r["patient_id"]
    return labels, pats


def load_cptac_case_map(manifest_dir: Path, cohort: str) -> dict[str, str]:
    """{slide_id (DICOM instance uuid) -> case_id} from `<cohort>_custom_list_of_wsis.csv`
    (`wsi` column = `<cohort>/<case_id>/<study>/<series>/<uuid>.dcm`)."""
    path = Path(manifest_dir) / f"{cohort.lower().replace('-', '_')}_custom_list_of_wsis.csv"
    if not path.is_file():
        raise ExternalBenchmarkError(f"cptac_manifest_missing: {path}")
    out: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            parts = r["wsi"].split("/")
            if len(parts) < 3:
                continue
            out[Path(parts[-1]).stem] = parts[1]
    return out


# ---------------------------------------------------------------------- plan


@dataclass
class Side:
    """Slides of one side (train or test) paired under BOTH representations."""
    cohorts: tuple[str, ...]
    keys: list[tuple[str, str]] = field(default_factory=list)          # (cohort, slide_id), sorted
    y: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    patients: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=object))
    n_labeled: int = 0
    n_with_a: int = 0
    n_with_b: int = 0
    n_labeled_patients: int = 0
    labeled_a_y: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))      # Full-only view (dry-run info)
    labeled_a_patients: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=object))
    problems: list[str] = field(default_factory=list)

    @property
    def slide_ids(self) -> list[str]:
        return [s for _, s in self.keys]

    def patient_class_counts(self, y=None, patients=None) -> tuple[int, int]:
        y = self.y if y is None else y
        patients = self.patients if patients is None else patients
        pos = len(set(np.asarray(patients)[np.asarray(y) == 1].tolist()))
        neg = len(set(np.asarray(patients)[np.asarray(y) == 0].tolist()))
        return neg, pos


@dataclass
class TaskPlan:
    task: ExternalTask
    train: Side
    test: Side
    reasons: list[str]

    @property
    def eligible(self) -> bool:
        return not self.reasons

    @property
    def reason(self) -> str:
        return "; ".join(self.reasons)


def _read_side(task: ExternalTask, cfg: ExternalConfig, labels_root: Path, manifest_dir: Path, *, is_train: bool,
               has_a: Callable[[str, str], bool], has_b: Callable[[str, str], bool],
               harmonized_root: Path | None = None) -> Side:
    cohorts = task.train_cohorts if is_train else (task.test_cohort,)
    col = task.tcga_label_column if is_train else task.cptac_label_column
    pos = task.tcga_positive_label if is_train else task.cptac_positive_label
    side = Side(cohorts=cohorts)
    rows: list[tuple[str, str, int, str]] = []
    for cohort in cohorts:
        root = labels_root
        if is_train and task.tcga_label_source == "cptac_harmonized":
            if harmonized_root is None:
                side.problems.append("harmonized_labels_root_not_provided")
                continue
            root = harmonized_root
        path = root / cohort / "labels" / f"{col}.csv"
        if not path.is_file():
            side.problems.append(f"labels_missing: {path}")
            continue
        labels, csv_pats = read_label_file(path)
        case_map: dict[str, str] | None = None
        for sid, raw in labels.items():
            try:
                if is_train:
                    pid = patient_of_tcga_slide(sid)
                elif sid in csv_pats:
                    pid = csv_pats[sid]
                else:
                    if case_map is None:
                        case_map = load_cptac_case_map(manifest_dir, cohort)
                    pid = case_map[sid]
            except (KeyError, ExternalBenchmarkError, OSError) as exc:
                side.problems.append(f"patient_id_unresolved: {cohort}/{sid} ({type(exc).__name__})")
                continue
            rows.append((cohort, sid, int(raw == pos), pid))
    rows.sort(key=lambda r: (r[0], r[1]))
    # patient-level label consistency (a patient must carry ONE label)
    lab_by_pat: dict[str, set[int]] = {}
    for _, _, y, pid in rows:
        lab_by_pat.setdefault(pid, set()).add(y)
    conflicts = sorted(p for p, s in lab_by_pat.items() if len(s) > 1)
    if conflicts:
        side.problems.append(f"patient_label_conflict: {len(conflicts)} patient(s), e.g. {conflicts[:3]}")
    side.n_labeled = len(rows)
    side.n_labeled_patients = len(lab_by_pat)
    a_rows = [r for r in rows if has_a(r[0], r[1])]
    b_rows = [r for r in rows if has_b(r[0], r[1])]
    side.n_with_a, side.n_with_b = len(a_rows), len(b_rows)
    side.labeled_a_y = np.array([r[2] for r in a_rows], dtype=int)
    side.labeled_a_patients = np.array([r[3] for r in a_rows], dtype=object)
    both = [r for r in rows if has_a(r[0], r[1]) and has_b(r[0], r[1])]
    side.keys = [(r[0], r[1]) for r in both]
    side.y = np.array([r[2] for r in both], dtype=int)
    side.patients = np.array([r[3] for r in both], dtype=object)
    return side


def plan_task(task: ExternalTask, cfg: ExternalConfig, *, labels_root: Path, manifest_dir: Path,
              has_a: Callable[[str, str], bool], has_b: Callable[[str, str], bool],
              allow_unverified_labels: bool = False, harmonized_root: Path | None = None) -> TaskPlan:
    """Decide eligibility from config + label/cache counts ONLY (never from any score)."""
    train = _read_side(task, cfg, labels_root, manifest_dir, is_train=True, has_a=has_a, has_b=has_b,
                       harmonized_root=harmonized_root)
    test = _read_side(task, cfg, labels_root, manifest_dir, is_train=False, has_a=has_a, has_b=has_b,
                      harmonized_root=harmonized_root)
    reasons: list[str] = []
    if task.status == "excluded":
        reasons.append(f"config_excluded: {task.exclude_reason}")
    if task.label_equivalence == "not_equivalent":
        reasons.append("label_not_equivalent")
    elif task.label_equivalence == "pending_audit" and not allow_unverified_labels:
        reasons.append("label_equivalence_pending_audit")
    for name, side in (("train", train), ("test", test)):
        reasons += [f"{name}: {p}" for p in side.problems]
    for name, side in (("train", train), ("test", test)):
        if side.n_labeled == 0:
            continue
        if side.n_with_a == 0 or side.n_with_b == 0:
            which = "a(full)" if side.n_with_a == 0 else "b(eaf)"
            reasons.append(f"representation_cache_missing: {name} side has 0 embeddings for representation {which}")
        else:
            worst = min(side.n_with_a, side.n_with_b) / side.n_labeled
            if worst < cfg.min_cache_coverage:
                reasons.append(f"representation_cache_incomplete: {name} coverage {worst:.3f} < {cfg.min_cache_coverage}")
    if not any(r.startswith("representation_cache") for r in reasons):
        for name, side, need in (("train", train, cfg.min_minority_train), ("test", test, cfg.min_minority_test)):
            neg, pos = side.patient_class_counts()
            if min(neg, pos) < need:
                reasons.append(f"insufficient_minority_patients: {name} min(neg={neg},pos={pos}) < {need}")
    return TaskPlan(task, train, test, reasons)


def coverage_rows(plan: TaskPlan, rep_a: str, rep_b: str) -> list[dict[str, Any]]:
    out = []
    for side_name, side in (("train", plan.train), ("test", plan.test)):
        neg, pos = side.patient_class_counts()
        out.append({
            "task_id": plan.task.task_id, "side": side_name, "cohorts": "+".join(side.cohorts), "representation_a": rep_a,
            "representation_b": rep_b, "n_labeled": side.n_labeled, "n_with_a": side.n_with_a, "n_with_b": side.n_with_b,
            "n_paired": len(side.keys), "n_patients_paired": len(set(side.patients.tolist())),
            "n_pos_patients_paired": pos, "n_neg_patients_paired": neg,
            "coverage_a": round(side.n_with_a / side.n_labeled, 4) if side.n_labeled else "",
            "coverage_b": round(side.n_with_b / side.n_labeled, 4) if side.n_labeled else "",
            "status": "ready" if plan.eligible else "excluded", "reason": plan.reason})
    return out


# ------------------------------------------------------------ cache resolution


def resolve_cache_dirs(cfg: ExternalConfig, representation: str, caches_root: Path,
                       overrides: Mapping[str, Path] | None = None) -> Callable[[str], Path]:
    """cohort -> embedding directory. TCGA-* under train_cache_key, CPTAC-* under test_cache_key.
    `overrides`: {cohort: dir}, or under '*' a base containing one sub-dir per cohort."""
    if representation not in cfg.representations:
        raise ExternalBenchmarkError(f"unknown representation {representation!r}; known {sorted(cfg.representations)}")
    sub = cfg.representations[representation].cache_subdir
    ov = dict(overrides or {})

    def resolve(cohort: str) -> Path:
        if cohort in ov:
            return Path(ov[cohort])
        if "*" in ov:
            return Path(ov["*"]) / cohort
        key = cfg.train_cache_key if cohort.startswith("TCGA-") else cfg.test_cache_key
        return Path(caches_root) / "wsi_eaf" / key / sub / cohort
    return resolve


def slide_file_exists(cohort_dir: Path, slide_id: str) -> bool:
    return any((Path(cohort_dir) / f"{slide_id}{s}").exists() for s in (".npyd", ".h5"))


# ------------------------------------------------------------- downstream head


def load_downstream_module():
    """Lazy import of scripts/evaluation/evaluate_wsi_downstream.py (not a package)."""
    name = "evaluate_wsi_downstream_for_external"
    if name in sys.modules:
        return sys.modules[name]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "evaluation" / "evaluate_wsi_downstream.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


HeadFit = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int], Callable[[np.ndarray], np.ndarray]]


def default_head_fit(device: str = "cpu") -> HeadFit:
    """EAGLE MLP head (train_mlp_head: AdamW+OneCycle, class-weighted CE, best-val-loss checkpoint)."""
    ewd = load_downstream_module()
    import torch
    dev = torch.device(device)

    def fit(X_tr, y_tr, X_val, y_val, seed):
        model = ewd.train_mlp_head(X_tr.astype(np.float32), y_tr.astype(np.int64), X_val.astype(np.float32),
                                   y_val.astype(np.int64), n_classes=2, device=dev, seed=int(seed))
        return lambda X: ewd.mlp_predict_proba(model, X.astype(np.float32), device=dev)[:, 1]
    return fit


# ------------------------------------------------------------------- folds


def make_folds(y: np.ndarray, groups: np.ndarray, *, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic patient-grouped stratified folds over the TCGA train pool ONLY.
    Pure function of (y, groups, seed): identical for Full and EAF."""
    from sklearn.model_selection import StratifiedGroupKFold

    folds = list(StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))
    tested: dict[Any, int] = {}
    for k, (tr, va) in enumerate(folds):
        ov = set(groups[tr]) & set(groups[va])
        if ov:
            raise ExternalAuditError(f"fold {k}: {len(ov)} patient(s) in both train and validation, e.g. {sorted(ov)[:3]}")
        for p in set(groups[va]):
            if p in tested:
                raise ExternalAuditError(f"patient {p!r} validated in folds {tested[p]} and {k}")
            tested[p] = k
    return folds


# -------------------------------------------------------------- fit / predict


@dataclass
class FoldRecord:
    fold: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    scaler_n: int
    scaler_mean_ok: bool
    val_rows_passed: int
    train_rows_passed: int


def run_mlp_seed(X_tr: np.ndarray, y_tr: np.ndarray, groups_tr: np.ndarray, X_te: np.ndarray, folds, *, seed: int,
                 head_fit: HeadFit) -> tuple[list[np.ndarray], np.ndarray, list[FoldRecord]]:
    """5 fold models on TCGA only; returns (per-fold CPTAC scores, ensemble mean, fold records)."""
    from sklearn.preprocessing import StandardScaler

    fold_scores, records = [], []
    for k, (tr, va) in enumerate(folds):
        if len(set(y_tr[tr].tolist())) < 2 or len(set(y_tr[va].tolist())) < 2:
            raise ExternalBenchmarkError(f"fold {k} (seed {seed}): train or validation part lacks a class")
        scaler = StandardScaler().fit(X_tr[tr])                    # TCGA fold-train only
        Xa, Xv, Xt = scaler.transform(X_tr[tr]), scaler.transform(X_tr[va]), scaler.transform(X_te)
        predict = head_fit(Xa, y_tr[tr], Xv, y_tr[va], seed + k)   # early stopping sees ONLY the TCGA validation fold
        fold_scores.append(np.asarray(predict(Xt), dtype=float))
        records.append(FoldRecord(
            k, np.asarray(tr), np.asarray(va), int(scaler.n_samples_seen_),
            bool(np.allclose(scaler.mean_, X_tr[tr].mean(axis=0), atol=1e-4)), len(Xv), len(Xa)))
    return fold_scores, np.mean(fold_scores, axis=0), records


def run_logreg(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, *, seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X_tr)                            # pooled TCGA train only
    clf = LogisticRegression(random_state=seed, **LOGREG_KWARGS).fit(scaler.transform(X_tr), y_tr)
    ok = bool(np.allclose(scaler.mean_, X_tr.mean(axis=0), atol=1e-4)) and int(scaler.n_samples_seen_) == len(X_tr)
    return clf.predict_proba(scaler.transform(X_te))[:, 1], ok


def _chk(task_id, classifier, seed, fold, check, passed, detail="") -> dict[str, Any]:
    return {"task_id": task_id, "classifier": classifier, "seed": seed, "fold": fold, "check": check,
            "passed": bool(passed), "detail": detail}


def task_level_audit(plan: TaskPlan) -> list[dict[str, Any]]:
    tid = plan.task.task_id
    pt, pe = set(plan.train.patients.tolist()), set(plan.test.patients.tolist())
    st, se = set(plan.train.slide_ids), set(plan.test.slide_ids)
    return [
        _chk(tid, "", "", "", "train_test_patient_disjoint", not (pt & pe),
             f"n_train_patients={len(pt)} n_test_patients={len(pe)} overlap={sorted(pt & pe)[:5]}"),
        _chk(tid, "", "", "", "train_test_slide_disjoint", not (st & se),
             f"n_train_slides={len(st)} n_test_slides={len(se)} overlap={sorted(st & se)[:5]}"),
        _chk(tid, "", "", "", "train_cohorts_tcga_only_test_cptac_only",
             all(c.startswith("TCGA-") for c, _ in plan.train.keys) and all(c.startswith("CPTAC-") for c, _ in plan.test.keys),
             f"train={sorted({c for c, _ in plan.train.keys})} test={sorted({c for c, _ in plan.test.keys})}"),
    ]


def mlp_fold_audit(plan: TaskPlan, seed: int, rec: FoldRecord, tag: str) -> list[dict[str, Any]]:
    tid = plan.task.task_id
    tr_ids = {plan.train.slide_ids[i] for i in rec.train_idx}
    va_ids = {plan.train.slide_ids[i] for i in rec.val_idx}
    te_ids = set(plan.test.slide_ids)
    tr_p = {plan.train.patients[i] for i in rec.train_idx}
    va_p = {plan.train.patients[i] for i in rec.val_idx}
    te_p = set(plan.test.patients.tolist())
    all_train_ids = set(plan.train.slide_ids)
    f = rec.fold
    return [
        _chk(tid, "mlp", seed, f, f"{tag}:cptac_not_in_train_or_val", not ((tr_ids | va_ids) & te_ids) and not ((tr_p | va_p) & te_p),
             f"n_train={len(tr_ids)} n_val={len(va_ids)}"),
        _chk(tid, "mlp", seed, f, f"{tag}:val_disjoint_from_train_patients", not (tr_p & va_p), f"overlap={sorted(tr_p & va_p)[:3]}"),
        _chk(tid, "mlp", seed, f, f"{tag}:early_stopping_val_is_tcga_only",
             va_ids <= all_train_ids and rec.val_rows_passed == len(rec.val_idx) and not (va_ids & te_ids),
             f"val_rows={rec.val_rows_passed}"),
        _chk(tid, "mlp", seed, f, f"{tag}:scaler_fit_on_tcga_train_fold_only",
             rec.scaler_n == len(rec.train_idx) and rec.scaler_mean_ok and rec.train_rows_passed == len(rec.train_idx),
             f"scaler_n={rec.scaler_n} n_train={len(rec.train_idx)}"),
    ]


@dataclass
class TaskRunOutput:
    pred_rows: list[dict[str, Any]]
    audit_rows: list[dict[str, Any]]


def run_task(plan: TaskPlan, X: Mapping[str, tuple[np.ndarray, np.ndarray]], *, classifiers: Sequence[str],
             seeds: Sequence[int], n_folds: int, head_fit: HeadFit | None, rep_a: str, rep_b: str) -> TaskRunOutput:
    """X[rep] = (X_train (n_tr,d), X_test (n_te,d)) built from the SAME plan keys for both reps."""
    tid = plan.task.task_id
    y_tr, g_tr = plan.train.y, plan.train.patients
    y_te = plan.test.y
    preds: list[dict[str, Any]] = []
    audit = task_level_audit(plan)
    te_slides, te_pats = plan.test.slide_ids, plan.test.patients

    def add(cls, seed, fold, rep, scores):
        for i, s in enumerate(scores):
            preds.append({"task_id": tid, "classifier": cls, "seed": seed, "fold_or_ensemble": fold, "representation": rep,
                          "slide_id": te_slides[i], "patient_id": str(te_pats[i]), "y_true": int(y_te[i]), "y_score": float(s)})

    for rep in (rep_a, rep_b):
        if X[rep][0].shape[0] != len(y_tr) or X[rep][1].shape[0] != len(y_te):
            raise ExternalPairingError(f"{tid}: {rep} embedding rows do not match the planned paired slide lists")
    for seed in seeds:
        folds = make_folds(y_tr, g_tr, n_folds=n_folds, seed=seed)      # ONE split, shared by both reps
        for cls in classifiers:
            if cls == "mlp":
                if head_fit is None:
                    raise ExternalBenchmarkError("mlp classifier requested but no head_fit provided")
                recs: dict[str, list[FoldRecord]] = {}
                for rep in (rep_a, rep_b):
                    fscores, ens, recs[rep] = run_mlp_seed(X[rep][0], y_tr, g_tr, X[rep][1], folds, seed=seed, head_fit=head_fit)
                    for k, fs in enumerate(fscores):
                        add("mlp", seed, str(k), rep, fs)
                    add("mlp", seed, "ensemble", rep, ens)
                    for rec in recs[rep]:
                        audit += mlp_fold_audit(plan, seed, rec, rep)
                same = all(np.array_equal(a.train_idx, b.train_idx) and np.array_equal(a.val_idx, b.val_idx)
                           for a, b in zip(recs[rep_a], recs[rep_b])) and len(recs[rep_a]) == len(recs[rep_b])
                audit.append(_chk(tid, "mlp", seed, "all", "full_eaf_identical_train_val_folds", same, f"n_folds={len(folds)}"))
            elif cls == "logreg":
                oks = []
                for rep in (rep_a, rep_b):
                    sc, ok = run_logreg(X[rep][0], y_tr, X[rep][1], seed=seed)
                    oks.append(ok)
                    add("logreg", seed, "single", rep, sc)
                audit.append(_chk(tid, "logreg", seed, "pooled", "scaler_fit_on_tcga_train_only", all(oks), ""))
            else:
                raise ExternalBenchmarkError(f"unknown classifier {cls!r}")
    return TaskRunOutput(preds, audit)


def audit_ok(rows: Iterable[Mapping[str, Any]]) -> bool:
    rows = list(rows)
    return bool(rows) and all(bool(r["passed"]) for r in rows)


# -------------------------------------------------------------------- results


def _final_rows(pred_rows: Sequence[Mapping[str, Any]], task_id: str, classifier: str, reps: Sequence[str]):
    by: dict[tuple[int, str], dict[str, Mapping[str, Any]]] = {}
    for r in pred_rows:
        if r["task_id"] == task_id and r["classifier"] == classifier and r["fold_or_ensemble"] in FINAL_FOLD_LABELS \
                and r["representation"] in reps:
            by.setdefault((int(r["seed"]), r["representation"]), {})[r["slide_id"]] = r
    return by


def aligned_arrays(pred_rows, task_id: str, classifier: str, rep_a: str, rep_b: str):
    """(y, patients, scores_a (S,n), scores_b (S,n), seeds); raises ExternalPairingError unless
    Full/EAF test slides, patients and labels are perfectly paired (also across seeds)."""
    by = _final_rows(pred_rows, task_id, classifier, (rep_a, rep_b))
    seeds = sorted({k[0] for k in by})
    if not seeds:
        raise ExternalPairingError(f"{task_id}/{classifier}: no final predictions")
    ref_ids = y = pats = None
    sa, sb = [], []
    for seed in seeds:
        if (seed, rep_a) not in by or (seed, rep_b) not in by:
            raise ExternalPairingError(f"{task_id}/{classifier}: predictions missing for seed {seed}")
        a, b = by[(seed, rep_a)], by[(seed, rep_b)]
        if set(a) != set(b):
            raise ExternalPairingError(
                f"{task_id}/{classifier}: {rep_a} and {rep_b} test slides differ (only-a={sorted(set(a) - set(b))[:3]}, "
                f"only-b={sorted(set(b) - set(a))[:3]})")
        ids = sorted(a)
        for i in ids:
            if (int(a[i]["y_true"]), str(a[i]["patient_id"])) != (int(b[i]["y_true"]), str(b[i]["patient_id"])):
                raise ExternalPairingError(f"{task_id}/{classifier}: label/patient mismatch Full vs EAF for slide {i!r}")
        if ref_ids is None:
            ref_ids = ids
            y = np.array([int(a[i]["y_true"]) for i in ids], dtype=int)
            pats = np.array([str(a[i]["patient_id"]) for i in ids], dtype=object)
        elif ids != ref_ids or any(int(a[i]["y_true"]) != y[j] for j, i in enumerate(ids)):
            raise ExternalPairingError(f"{task_id}/{classifier}: test slide set/labels differ across seeds")
        sa.append([float(a[i]["y_score"]) for i in ids])
        sb.append([float(b[i]["y_score"]) for i in ids])
    return y, pats, np.array(sa), np.array(sb), seeds


def sklearn_metrics(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score

    pred = (score >= 0.5).astype(int)
    return {"auroc": float(roc_auc_score(y, score)), "auprc": float(average_precision_score(y, score)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro"))}


def result_rows(pred_rows: Sequence[Mapping[str, Any]], plans: Sequence[TaskPlan], rep_a: str, rep_b: str, *,
                classifiers: Sequence[str], n_bootstrap: int, bootstrap_seed: int,
                replicates: dict | None = None):
    task_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    for plan in plans:
        t = plan.task
        n_train_pat = len(set(plan.train.patients.tolist()))
        for cls in classifiers:
            y, pats, sa, sb, seeds = aligned_arrays(pred_rows, t.task_id, cls, rep_a, rep_b)
            n_pat, n_sl = len(set(pats.tolist())), len(y)
            for rep, sc in ((rep_a, sa), (rep_b, sb)):
                per = [sklearn_metrics(y, sc[i]) for i in range(len(seeds))]
                for m in METRICS:
                    v = np.array([p[m] for p in per])
                    task_rows.append({
                        "task_id": t.task_id, "train_cohorts": t.train_cohorts_str, "test_cohort": t.test_cohort, "classifier": cls,
                        "representation": rep, "metric": m, "metric_tier": METRIC_TIER[m], "mean_over_seeds": float(v.mean()),
                        "sd_across_seeds": float(v.std(ddof=1)) if len(v) > 1 else float("nan"), "n_seeds": len(seeds),
                        "n_train_patients": n_train_pat, "n_test_patients": n_pat, "n_test_slides": n_sl,
                        "train_prevalence": float(plan.train.y.mean()), "test_prevalence": float(y.mean()),
                        "label_equivalence": t.label_equivalence, "equivalence_caveat": t.equivalence_caveat,
                        "tcga_label_source": t.tcga_label_source})
            res = paired_delta_repeated_cv_patient_clustered(y, pats, sa, sb, n_bootstrap=n_bootstrap, seed=bootstrap_seed,
                                                             return_replicates=replicates is not None)
            for m in METRICS:
                r = res[m]
                if replicates is not None:
                    replicates[(t.task_id, cls, m)] = r.replicate_deltas
                delta_rows.append({
                    "task_id": t.task_id, "train_cohorts": t.train_cohorts_str, "test_cohort": t.test_cohort, "classifier": cls,
                    "representation_a": rep_a, "representation_b": rep_b, "metric": m, "metric_tier": METRIC_TIER[m],
                    "mean_a": r.mean_a, "mean_b": r.mean_b, "delta_mean": r.delta_mean,
                    "sd_delta_across_seeds": r.sd_delta_across_seeds, "ci_low": r.ci_low, "ci_high": r.ci_high,
                    "n_seeds": r.n_seeds, "n_test_patients": n_pat, "n_test_slides": n_sl, "n_bootstrap": r.n_valid,
                    "label_equivalence": t.label_equivalence, "equivalence_caveat": t.equivalence_caveat,
                        "tcga_label_source": t.tcga_label_source})
    return task_rows, delta_rows


CI_METHOD = ("LEGACY percentile 2.5/97.5 of the mean of per-task (seed-averaged, patient-clustered) replicate deltas; "
             "tasks resampled independently")
JOINT_CI_METHOD = "joint_cohort_patient_bootstrap"
MAX_DROP_FRACTION = 0.05


def joint_replicates_from_predictions(pred_rows: Sequence[Mapping[str, Any]], cohort_of: Mapping[str, str],
                                      rep_a: str, rep_b: str, *, classifiers: Sequence[str], n_bootstrap: int,
                                      bootstrap_seed: int, metrics: Sequence[str] = METRICS):
    """Joint cohort-patient bootstrap over ALL tasks x classifiers at once (draws depend on the cohort only,
    so they are shared across tasks, classifiers, representations and seeds). Returns
    ({(task_id, classifier, metric): (B,) deltas with NaN for single-class resamples}, JointBootstrapResult)."""
    items = []
    for tid, cohort in cohort_of.items():
        for cls in classifiers:
            y, pats, sa, sb, _ = aligned_arrays(pred_rows, tid, cls, rep_a, rep_b)
            items.append(JointTaskInput((tid, cls), cohort, y, pats, sa, sb))
    res = joint_cohort_patient_bootstrap(items, metrics=metrics, n_bootstrap=n_bootstrap, seed=bootstrap_seed)
    if not res.shared_draw_verified:
        raise ExternalBenchmarkError("joint bootstrap internal assertion failed: tasks of a cohort did not share the patient draw")
    return {(k[0], k[1], m): v for (k, m), v in res.deltas.items()}, res


def _joint_ci(task_arrs: Sequence[np.ndarray], group_index: Sequence[Sequence[int]] | None = None,
              n_requested: int | None = None) -> dict[str, Any]:
    """CI of the macro of same-draw task deltas. Tasks weight 1 (group_index None) or per-group means first,
    then groups equal. Rule: drop every replicate where ANY task is invalid (single class); if that drops
    more than 5% of replicates, fall back to the per-replicate mean over VALID tasks (rule recorded)."""
    M = np.vstack([np.asarray(a, float) for a in task_arrs])
    B = M.shape[1]
    ok = np.isfinite(M).all(axis=0)
    dropped = int(B - ok.sum())
    rule = "drop_whole_replicate"
    if B and dropped / B > MAX_DROP_FRACTION:
        rule = "mean_over_valid_tasks_per_replicate(dropped>5%)"
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if group_index is None:
            d = np.nanmean(M, axis=0)
        else:
            d = np.nanmean(np.vstack([np.nanmean(M[list(ix)], axis=0) for ix in group_index]), axis=0)
    keep = ok if rule == "drop_whole_replicate" else np.isfinite(d)
    d = d[keep]
    if len(d) == 0:
        lo = hi = float("nan")
    else:
        lo, hi = (float(v) for v in np.percentile(d, [2.5, 97.5]))
    return {"ci": (lo, hi), "n_any_invalid": dropped, "n_valid": int(len(d)), "n_dropped": int(B - len(d)), "rule": rule,
            "n_requested": int(n_requested if n_requested is not None else B)}


def macro_summary_rows(delta_rows: Sequence[Mapping[str, Any]], group_of: Mapping[str, str],
                       replicates: Mapping[tuple[str, str, str], np.ndarray | None] | None = None,
                       joint_replicates: Mapping[tuple[str, str, str], np.ndarray] | None = None) -> list[dict[str, Any]]:
    """macro_type: per_task_equal (each task weight 1), per_biological_group (each group weight 1; tasks are
    averaged within a group first) and group_detail (one row per group). Descriptive; no p-values.
    `joint_replicates` (preferred): same-draw task deltas from the joint cohort-patient bootstrap.
    `replicates` (legacy): independent per-task draws (kept for API compatibility)."""
    replicates = replicates or {}
    out: list[dict[str, Any]] = []
    keyed: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for r in delta_rows:
        keyed.setdefault((r["classifier"], r["metric"]), []).append(r)
    nan2 = (float("nan"), float("nan"))

    def rec(cls, m, mtype, group, rs, groups_n, mean_a, mean_b, delta, ci, npos, weighting, jinfo=None):
        row = {"classifier": cls, "metric": m, "metric_tier": METRIC_TIER[m], "macro_type": mtype, "biological_group": group,
               "n_tasks": len(rs), "n_groups": groups_n, "mean_a": float(mean_a), "mean_b": float(mean_b),
               "delta_mean": float(delta), "ci_low": ci[0], "ci_high": ci[1], "n_tasks_delta_positive": npos,
               "weighting": weighting}
        if jinfo is None:
            row.update({"ci_method": CI_METHOD, "n_bootstrap_requested": "", "n_bootstrap_valid": "",
                        "n_bootstrap_dropped": "", "n_bootstrap_any_task_invalid": "", "drop_rule": "", "bootstrap_joint_ok": False})
        else:
            row.update({"ci_method": JOINT_CI_METHOD, "n_bootstrap_requested": jinfo["n_requested"],
                        "n_bootstrap_valid": jinfo["n_valid"], "n_bootstrap_dropped": jinfo["n_dropped"],
                        "n_bootstrap_any_task_invalid": jinfo["n_any_invalid"],
                        "drop_rule": jinfo["rule"], "bootstrap_joint_ok": True})
        return row

    for (cls, m), rs in sorted(keyed.items()):
        groups: dict[str, list[Mapping[str, Any]]] = {}
        for r in rs:
            groups.setdefault(group_of[r["task_id"]], []).append(r)
        rep = lambda xs: [replicates.get((x["task_id"], cls, m)) for x in xs]  # noqa: E731
        jk = lambda xs: [joint_replicates[(x["task_id"], cls, m)] for x in xs] if joint_replicates else None  # noqa: E731
        gnames = sorted(groups)
        jt = _joint_ci(jk(rs)) if joint_replicates else None
        out.append(rec(cls, m, "per_task_equal", "ALL", rs, len(groups), np.mean([float(x["mean_a"]) for x in rs]),
                       np.mean([float(x["mean_b"]) for x in rs]), np.mean([float(x["delta_mean"]) for x in rs]),
                       jt["ci"] if jt else (_ci_legacy(rep(rs)) if replicates else nan2),
                       int(sum(float(x["delta_mean"]) > 0 for x in rs)), "each task weight 1", jt))
        gvals = {g: (np.mean([float(x["mean_a"]) for x in v]), np.mean([float(x["mean_b"]) for x in v]),
                     np.mean([float(x["delta_mean"]) for x in v])) for g, v in groups.items()}
        if joint_replicates:
            order = [x for g in gnames for x in groups[g]]
            idx, k = [], 0
            for g in gnames:
                idx.append(range(k, k + len(groups[g])))
                k += len(groups[g])
            jg = _joint_ci(jk(order), idx)
            gci = jg["ci"]
        else:
            jg, gci = None, nan2
            if replicates and all(a is not None and len(a) for x in rs for a in [replicates.get((x["task_id"], cls, m))]):
                n = min(len(replicates[(x["task_id"], cls, m)]) for x in rs)
                gd = np.mean([np.mean([replicates[(x["task_id"], cls, m)][:n] for x in v], axis=0) for v in groups.values()], axis=0)
                gci = (float(np.percentile(gd, 2.5)), float(np.percentile(gd, 97.5)))
        out.append(rec(cls, m, "per_biological_group", "ALL", rs, len(groups), np.mean([v[0] for v in gvals.values()]),
                       np.mean([v[1] for v in gvals.values()]), np.mean([v[2] for v in gvals.values()]), gci,
                       int(sum(v[2] > 0 for v in gvals.values())),
                       "each biological_group weight 1 (task deltas averaged within group first); "
                       "n_tasks_delta_positive counts groups", jg))
        for g in gnames:
            v = groups[g]
            jd = _joint_ci(jk(v)) if joint_replicates else None
            out.append(rec(cls, m, "group_detail", g, v, 1, gvals[g][0], gvals[g][1], gvals[g][2],
                           jd["ci"] if jd else (_ci_legacy(rep(v)) if replicates else nan2),
                           int(sum(float(x["delta_mean"]) > 0 for x in v)), "mean over the group's tasks, each task weight 1", jd))
    return out


def _ci_legacy(arrs: Sequence[np.ndarray | None]) -> tuple[float, float]:
    """LEGACY (independent per-task draws, ignores shared CPTAC patients): percentile CI of the mean of
    per-task replicate deltas, truncated to the shortest valid list."""
    arrs = [a for a in arrs if a is not None]
    if not arrs or any(len(a) == 0 for a in arrs):
        return float("nan"), float("nan")
    n = min(len(a) for a in arrs)
    d = np.mean([a[:n] for a in arrs], axis=0)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi)


# ------------------------------------------------------------------ run dir


def write_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def new_run_dir(out_base: Path, benchmark_id: str, tag: str, timestamp: str) -> Path:
    d = Path(out_base) / benchmark_id / f"{timestamp}__{tag}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def default_out_base(data_root: Path) -> Path:
    return Path(data_root) / RESULT_SUBPATH


def git_sha(repo_root: Path = REPO_ROOT) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def checkpoint_hashes(registry_id: str | None, registry_path: Path = REPRESENTATIONS_TOML) -> dict[str, str]:
    if not registry_id:
        return {}
    try:
        reps = tomllib.loads(Path(registry_path).read_text(encoding="utf-8")).get("representations", {})
    except OSError:
        return {}
    e = reps.get(registry_id, {})
    if "alias_of" in e:
        e = reps.get(e["alias_of"], e)
    return {k: v for k, v in e.items() if k.endswith("_sha256")}


MACRO_BOOTSTRAP_DESC = (
    "joint_cohort_patient_bootstrap: per replicate ONE patient(case) resample per test cohort, shared by all tasks "
    "of the cohort, Full/EAF, all seeds and both classifiers; task deltas (seed-averaged) of the same draw averaged "
    "into per_task_equal / per_biological_group / group_detail; percentile 2.5/97.5; replicates with a single-class "
    "resample in any task dropped whole (fallback: mean over valid tasks if >5% dropped)")


def write_abort(out_dir: Path, exc: BaseException) -> None:
    (Path(out_dir) / "RUN_ABORTED.json").write_text(json.dumps(
        {"status": "aborted", "reason": f"{type(exc).__name__}: {exc}", "utc": datetime.now(timezone.utc).isoformat()}, indent=2))


def execute_run(cfg: ExternalConfig, plans: Sequence[TaskPlan], exclusions: list[dict[str, Any]],
                coverage: list[dict[str, Any]], *, out_dir: Path, rep_a: str, rep_b: str, classifiers: Sequence[str],
                seeds: Sequence[int], n_bootstrap: int, res_a, res_b, load_embedding, head_fit: HeadFit | None,
                command: str = "", allow_unverified_labels: bool = False,
                label_equivalence_ok: bool | None = None, harmonized_root: Path | None = None) -> dict[str, Any]:
    """Write everything into `out_dir`; RUN_COMPLETE.json LAST and only on success, RUN_ABORTED.json
    on ANY BaseException (then re-raised)."""
    try:
        return _execute(cfg, plans, exclusions, coverage, out_dir, rep_a, rep_b, classifiers, seeds, n_bootstrap, res_a, res_b,
                        load_embedding, head_fit, command, allow_unverified_labels, label_equivalence_ok,
                        harmonized_root)
    except BaseException as exc:  # incl. SystemExit / KeyboardInterrupt
        write_abort(out_dir, exc)
        raise


def _embed_matrix(keys, res, load_embedding, what: str) -> np.ndarray:
    rows = []
    for cohort, sid in keys:
        e = load_embedding(res(cohort), sid)
        if e is None:
            raise ExternalBenchmarkError(f"embedding for {what} slide {cohort}/{sid} vanished/corrupt after pairing")
        rows.append(np.asarray(e, dtype=np.float32).reshape(-1))
    dims = {r.shape[0] for r in rows}
    if len(dims) != 1:
        raise ExternalBenchmarkError(f"{what}: inconsistent embedding dims {sorted(dims)}")
    return np.stack(rows)


def _execute(cfg, plans, exclusions, coverage, out_dir, rep_a, rep_b, classifiers, seeds, n_bootstrap, res_a, res_b,
             load_embedding, head_fit, command, allow_unverified_labels, label_equivalence_ok=None, harmonized_root=None):
    import time

    t0 = time.time()
    planned_ids = [p.task.task_id for p in plans]          # frozen BEFORE any embedding is loaded / model trained
    planned_sha = hashlib.sha256(json.dumps(planned_ids).encode()).hexdigest()
    pred_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    executed: list[str] = []
    for plan in plans:
        X = {}
        for rep, res in ((rep_a, res_a), (rep_b, res_b)):
            X[rep] = (_embed_matrix(plan.train.keys, res, load_embedding, f"{rep} train"),
                      _embed_matrix(plan.test.keys, res, load_embedding, f"{rep} test"))
            if X[rep][0].shape[1] != X[rep][1].shape[1]:
                raise ExternalBenchmarkError(f"{plan.task.task_id}: {rep} train/test embedding dims differ")
        out = run_task(plan, X, classifiers=classifiers, seeds=seeds, n_folds=cfg.n_folds, head_fit=head_fit,
                       rep_a=rep_a, rep_b=rep_b)
        pred_rows += out.pred_rows
        audit_rows += out.audit_rows
        executed.append(plan.task.task_id)
        print(f"  done {plan.task.task_id} ({time.time() - t0:.0f}s)", flush=True)
    audit_rows.append(_chk("ALL", "", "", "", "task_inclusion_decided_from_config_not_performance",
                           executed == planned_ids,
                           f"config_sha256={cfg.config_sha256}; planned_task_ids_sha256={planned_sha}; "
                           f"n_planned={len(planned_ids)}; n_executed={len(executed)}"))
    ok = audit_ok(audit_rows)
    write_csv(out_dir / "external_split_audit.csv", AUDIT_FIELDS, audit_rows)
    write_csv(out_dir / "predictions.csv", PREDICTION_FIELDS, pred_rows)
    if not ok:
        bad = [r for r in audit_rows if not r["passed"]]
        raise ExternalAuditError(f"external split audit failed ({len(bad)} check(s)), e.g. {bad[0]['check']} for {bad[0]['task_id']}")

    t1 = time.time()
    task_rows, delta_rows = result_rows(pred_rows, plans, rep_a, rep_b, classifiers=classifiers, n_bootstrap=n_bootstrap,
                                        bootstrap_seed=cfg.bootstrap_seed)
    boot_s = time.time() - t1
    t2 = time.time()
    joint, jres = joint_replicates_from_predictions(
        pred_rows, {p.task.task_id: p.task.test_cohort for p in plans}, rep_a, rep_b, classifiers=classifiers,
        n_bootstrap=n_bootstrap, bootstrap_seed=cfg.bootstrap_seed)
    macro = macro_summary_rows(delta_rows, {p.task.task_id: p.task.biological_group for p in plans}, joint_replicates=joint)
    joint_s = time.time() - t2
    write_csv(out_dir / "task_results.csv", TASK_RESULT_FIELDS, task_rows)
    write_csv(out_dir / "paired_deltas.csv", PAIRED_DELTA_FIELDS, delta_rows)
    write_csv(out_dir / "macro_summary.csv", MACRO_FIELDS, macro)
    write_csv(out_dir / "exclusions.csv", EXCLUSION_FIELDS, exclusions)
    write_csv(out_dir / "coverage.csv", COVERAGE_FIELDS, coverage)
    cohorts = sorted({c for p in plans for c, _ in p.train.keys + p.test.keys})
    prov = {
        "schema": "eaf.external_benchmark_run.v1", "benchmark_id": cfg.benchmark_id, "git_sha": git_sha(), "command": command,
        "representation_a": rep_a, "representation_b": rep_b, "classifiers": list(classifiers), "primary_classifier": "mlp",
        "seeds": list(seeds), "n_folds": cfg.n_folds, "n_bootstrap": n_bootstrap, "bootstrap_seed": cfg.bootstrap_seed,
        "bootstrap": "patient(case)-clustered on CPTAC, ONE shared draw per replicate across seeds, delta averaged over seeds (task level)",
        "macro_bootstrap": MACRO_BOOTSTRAP_DESC,
        "config_path": cfg.path, "config_sha256": cfg.config_sha256, "planned_task_ids": planned_ids,
        "planned_task_ids_sha256": planned_sha,
        "cache_roots": {rep: {c: str(res(c)) for c in cohorts} for rep, res in ((rep_a, res_a), (rep_b, res_b))},
        "checkpoint_sha256": {rep: checkpoint_hashes(cfg.representations[rep].registry_id) for rep in (rep_a, rep_b)},
        "inclusion": {"min_minority_patients_train": cfg.min_minority_train, "min_minority_patients_test": cfg.min_minority_test,
                      "min_cache_coverage": cfg.min_cache_coverage},
        "mlp_head": {"source": "scripts/evaluation/evaluate_wsi_downstream.py::train_mlp_head", "head_seed": "seed + fold",
                     "scaler": "StandardScaler fit on TCGA fold-train only", "early_stopping": "best val loss on held-out TCGA fold"},
        "logreg_kwargs": LOGREG_KWARGS, "label_equivalence": {p.task.task_id: [p.task.label_equivalence, p.task.equivalence_caveat] for p in plans}, "allow_unverified_labels": allow_unverified_labels,
        "tcga_label_source": {p.task.task_id: p.task.tcga_label_source for p in plans},
        "equivalence_notes": {p.task.task_id: p.task.equivalence_notes for p in plans},
        "harmonized_labels_root": str(harmonized_root) if harmonized_root is not None else None,
        "harmonized_provenance_sha256": (harmonized_provenance_sha(harmonized_root) if harmonized_root is not None
                                         and any(p.task.tcga_label_source == "cptac_harmonized" for p in plans) else None),
        "cptac_used_for_training_or_selection": False, "n_tasks_run": len(plans), "n_tasks_excluded": len(exclusions),
        "timing_s": {"train_and_predict": round(t1 - t0, 1), "bootstrap": round(boot_s, 1), "joint_bootstrap": round(joint_s, 1)},
        "utc": datetime.now(timezone.utc).isoformat()}
    (out_dir / "run_provenance.json").write_text(json.dumps(prov, indent=2))
    complete = {"status": "complete", "completed_utc": datetime.now(timezone.utc).isoformat(), "n_tasks_run": len(plans),
                "n_tasks_excluded": len(exclusions), "seeds": list(seeds), "audit_ok": ok, "representation": rep_b,
                "primary_classifier": "mlp", "benchmark_id": cfg.benchmark_id, "label_equivalence_override": allow_unverified_labels,
                "joint_bootstrap_ok": bool(jres.shared_draw_verified), "label_equivalence_ok": label_equivalence_ok}
    (out_dir / "RUN_COMPLETE.json").write_text(json.dumps(complete, indent=2))      # LAST
    return complete


# --------------------------------------------------------- recompute (no training)

RECOMPUTE_COPY_FILES = ("predictions.csv", "task_results.csv", "exclusions.csv", "coverage.csv", "external_split_audit.csv")
RECOMPUTE_REQUIRED = RECOMPUTE_COPY_FILES + ("paired_deltas.csv", "run_provenance.json", "RUN_COMPLETE.json")
DEFAULT_RECOMPUTE_REASON = ("macro / biological-group CIs recomputed with the joint cohort-patient bootstrap "
                            "(tasks of a cohort share CPTAC patients); task-level rows unchanged")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _num(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def compare_rows(new: Sequence[Mapping[str, Any]], old: Sequence[Mapping[str, str]], fields: Sequence[str], key_fields: Sequence[str],
                 *, rtol: float = 1e-9, atol: float = 1e-12) -> list[str]:
    """Differences between recomputed rows and source CSV rows (numeric within tolerance, others as text)."""
    def k(r):
        return tuple(str(r[f]) for f in key_fields)
    problems: list[str] = []
    nm, om = {k(r): r for r in new}, {k(r): r for r in old}
    if len(nm) != len(new) or len(om) != len(old):
        problems.append("duplicate keys")
    if set(nm) != set(om):
        problems.append(f"row sets differ: only-new={sorted(set(nm) - set(om))[:3]} only-old={sorted(set(om) - set(nm))[:3]}")
    for key in sorted(set(nm) & set(om)):
        for f in fields:
            a, b = nm[key][f], om[key].get(f)
            fa, fb = _num(a), _num(b)
            if fa is not None and fb is not None:
                same = (np.isnan(fa) and np.isnan(fb)) or np.isclose(fa, fb, rtol=rtol, atol=atol)
            else:
                same = str(a) == str(b)
            if not same:
                problems.append(f"{key} {f}: recomputed={a!r} source={b!r}")
    return problems


def check_source_run_complete(src: Path) -> dict[str, Any]:
    src = Path(src)
    if not src.is_dir():
        raise ExternalBenchmarkError(f"source run dir not found: {src}")
    if (src / "RUN_ABORTED.json").exists():
        raise ExternalBenchmarkError(f"source run is ABORTED: {src}")
    if not (src / "RUN_COMPLETE.json").is_file():
        raise ExternalBenchmarkError(f"source run has no RUN_COMPLETE.json (incomplete): {src}")
    done = json.loads((src / "RUN_COMPLETE.json").read_text())
    if done.get("status") != "complete" or done.get("audit_ok") is not True:
        raise ExternalBenchmarkError(f"source RUN_COMPLETE.json is not status=complete/audit_ok=true: {done}")
    missing = [f for f in RECOMPUTE_REQUIRED if not (src / f).is_file()]
    if missing:
        raise ExternalBenchmarkError(f"source run misses {missing}")
    return done


def recompute_summary(src_dir: Path, out_dir: Path, cfg: ExternalConfig, *, reason: str = DEFAULT_RECOMPUTE_REASON,
                      label_equivalence_ok: bool | None = None, command: str = "", n_bootstrap: int | None = None) -> dict[str, Any]:
    """Re-derive paired_deltas.csv (verified identical to the source) and macro_summary.csv (joint bootstrap) from a
    COMPLETE run's predictions.csv, without training. `out_dir` must not exist (exist_ok=False); the source is
    only read. RUN_ABORTED.json on any failure (then re-raised), RUN_COMPLETE.json LAST."""
    import shutil

    src_dir, out_dir = Path(src_dir), Path(out_dir)
    src_done = check_source_run_complete(src_dir)                # refuse BEFORE creating anything
    if out_dir.resolve() == src_dir.resolve():
        raise ExternalBenchmarkError("--out-run-dir must differ from the source run dir")
    out_dir.mkdir(parents=True, exist_ok=False)
    try:
        prov_src = json.loads((src_dir / "run_provenance.json").read_text())
        rep_a, rep_b = prov_src["representation_a"], prov_src["representation_b"]
        classifiers = list(prov_src["classifiers"])
        n_boot = int(n_bootstrap if n_bootstrap is not None else prov_src["n_bootstrap"])
        bseed = int(prov_src["bootstrap_seed"])
        for f in RECOMPUTE_COPY_FILES:
            shutil.copyfile(src_dir / f, out_dir / f)
        pred_rows = read_csv_rows(src_dir / "predictions.csv")
        task_src = read_csv_rows(src_dir / "task_results.csv")
        delta_src = read_csv_rows(src_dir / "paired_deltas.csv")
        cfg_tasks = {t.task_id: t for t in cfg.tasks}
        task_ids = list(dict.fromkeys(r["task_id"] for r in delta_src))
        unknown = [t for t in task_ids if t not in cfg_tasks]
        if unknown:
            raise ExternalBenchmarkError(f"task ids of the source run missing from the config: {unknown}")
        cohort_of = {}
        for r in delta_src:
            if cfg_tasks[r["task_id"]].test_cohort != r["test_cohort"]:
                raise ExternalBenchmarkError(f"{r['task_id']}: test cohort in source {r['test_cohort']!r} != config")
            cohort_of[r["task_id"]] = r["test_cohort"]
        group_of = {t: cfg_tasks[t].biological_group for t in task_ids}
        # --- task level: rebuild with the UNCHANGED per-task function and verify identity with the source
        n_train = {t: int(_num(next(r for r in task_src if r["task_id"] == t)["n_train_patients"])) for t in task_ids}

        class _P:  # minimal plan facade for result_rows
            pass
        plans = []
        for t in task_ids:
            p = _P()
            p.task = cfg_tasks[t]
            tr = next(r for r in task_src if r["task_id"] == t)
            p.train = type("S", (), {"patients": np.array([f"p{i}" for i in range(n_train[t])], dtype=object),
                                     "y": np.full(1, float(tr["train_prevalence"]))})()
            plans.append(p)
        task_rows, delta_rows = result_rows(pred_rows, plans, rep_a, rep_b, classifiers=classifiers, n_bootstrap=n_boot,
                                            bootstrap_seed=bseed)
        src_label = {r["task_id"]: (r.get("tcga_label_source") or "standard") for r in task_src}
        for r in task_rows:                     # label source is a property of the SOURCE run, not of today's config
            r["tcga_label_source"] = src_label[r["task_id"]]
        num_task = [f for f in TASK_RESULT_FIELDS if f not in ("task_id", "train_cohorts", "test_cohort", "classifier", "representation",
                                                                "metric", "metric_tier", "label_equivalence", "equivalence_caveat", "tcga_label_source")]
        prob = compare_rows(task_rows, task_src, num_task, ("task_id", "classifier", "representation", "metric"))
        prob_d = compare_rows(delta_rows, delta_src, ("mean_a", "mean_b", "delta_mean", "sd_delta_across_seeds", "ci_low", "ci_high",
                                                      "n_seeds", "n_test_patients", "n_test_slides", "n_bootstrap"),
                              ("task_id", "classifier", "metric"))
        if prob or prob_d:
            raise ExternalAuditError(f"recomputed task-level rows differ from source run: {(prob + prob_d)[:5]}")
        task_level_ok = True
        # keep source label-equivalence text columns verbatim (config may have moved on since the run)
        by_key = {(r["task_id"], r["classifier"], r["metric"]): r for r in delta_src}
        for r in delta_rows:
            src = by_key[(r["task_id"], r["classifier"], r["metric"])]
            r["label_equivalence"], r["equivalence_caveat"] = src.get("label_equivalence", ""), src.get("equivalence_caveat", "")
            r["tcga_label_source"] = src_label[r["task_id"]]    # runs before this column existed used standard labels
        # --- macro: joint bootstrap
        joint, jres = joint_replicates_from_predictions(pred_rows, cohort_of, rep_a, rep_b, classifiers=classifiers,
                                                        n_bootstrap=n_boot, bootstrap_seed=bseed)
        macro = macro_summary_rows(delta_rows, group_of, joint_replicates=joint)
        write_csv(out_dir / "paired_deltas.csv", PAIRED_DELTA_FIELDS, delta_rows)
        write_csv(out_dir / "macro_summary.csv", MACRO_FIELDS, macro)
        joint_ok = bool(jres.shared_draw_verified and task_level_ok)
        prov = dict(prov_src)
        prov.update({
            "macro_bootstrap": MACRO_BOOTSTRAP_DESC,
            "recompute": {
                "source_run": str(src_dir), "recompute_reason": reason, "git_sha": git_sha(), "command": command,
                "utc": datetime.now(timezone.utc).isoformat(), "n_bootstrap": n_boot, "bootstrap_seed": bseed,
                "config_sha256_now": cfg.config_sha256, "config_sha256_source": prov_src.get("config_sha256"),
                "config_changed_since_source": cfg.config_sha256 != prov_src.get("config_sha256"),
                "task_level_rows_identical_to_source": task_level_ok,
                "shared_draw_verified": bool(jres.shared_draw_verified),
                "cohort_draw_sha256": jres.draw_digests,
                "cohort_n_patients": {c: len(v) for c, v in jres.cohort_patients.items()},
                "cohort_of_task": cohort_of, "biological_group_of_task": group_of}})
        (out_dir / "run_provenance.json").write_text(json.dumps(prov, indent=2))
        complete = dict(src_done)
        complete.update({"completed_utc": datetime.now(timezone.utc).isoformat(), "recomputed_from": str(src_dir),
                         "joint_bootstrap_ok": joint_ok, "label_equivalence_ok": label_equivalence_ok})
        (out_dir / "RUN_COMPLETE.json").write_text(json.dumps(complete, indent=2))      # LAST
        return complete
    except BaseException as exc:
        write_abort(out_dir, exc)
        raise
