"""Canonical dataset / task / benchmark / representation metadata registry.

Phase 1 of the WSI evaluation refactor (see docs/wsi_evaluation.md). This
module is METADATA ONLY: it loads and validates the declarative TOML files
under configs/registry/, resolves canonical IDs onto the existing filesystem
layout (StoreLayout, `src/data/wsi/layout.py`), and resolves legacy cache
paths -- it never moves, generates, or mutates data.

Mirrors the existing `src/wsi_pipeline/experiment_registry.py` pattern
(tomllib + dataclasses + fail-closed validation) one layer up: that module
governs individual *training/evaluation runs*; this one governs the
dataset/task/benchmark/representation *scientific protocol* those runs
consume.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.data.wsi.layout import StoreLayout

REGISTRY_DIR = Path("configs/registry")

VALID_TASK_TYPES = {"binary_classification", "multiclass_classification", "survival"}
VALID_CONDITIONS = {"FF", "EF", "EE", "FE"}
VALID_FE_VALIDITY = {"supported", "diagnostic_only", "distribution_shift", "unsupported_for_primary_comparison"}


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_toml(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    data = tomllib.loads(raw.decode("utf-8"))
    if int(data.get("version", 0)) != 1:
        raise ValueError(f"Unsupported registry version in {path}")
    return data


# Kept in sync with scripts/evaluation/evaluate_wsi_downstream.py::_TASK_ALIASES
# (duplicated rather than imported: scripts/ is not an importable package and
# that module has import-time side effects unrelated to metadata loading).
# Both must be extended together whenever a new canonical_target alias is
# introduced in configs/registry/tasks.toml.
_TASK_ALIASES: dict[str, str] = {
    "pik3ca_mutation": "pik3ca_mutation",
    "kras_mutation": "kras_mutation",
    "braf_mutation": "braf_mutation",
    "egfr_mutation": "egfr_mutation",
    "stk11_mutation": "stk11_mutation",
    "tp53_mutation": "tp53_mutation",
    "msi_status": "msi_status", "msi_h": "msi_status",
    "pbrm1_mutation": "pbrm1_mutation",
    "progression_regression": "progression_regression",
    "valentino_msi": "valentino_msi",
    "slidelevel_coarse": "slidelevel_coarse",
    "os_valentino": "os_valentino",
}


def canonical_task_name(name: str) -> str:
    """Normalize spelling/capitalization variants of a target name to one key."""
    return _TASK_ALIASES.get(name.lower(), name.lower())


# --------------------------------------------------------------------------
# Dataset registry
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    source_family: str
    role: str
    raw_path: str
    raw_format: str
    cancer_type: str
    availability: str
    cache_key: str | None = None
    cache_cohort: str | None = None
    labels_path: str | None = None
    pathobench_dataset_key: str | None = None
    raw_manifest_path: str | None = None
    patient_metadata_path: str | None = None
    notes: str = ""

    def resolve_raw_path(self, layout: StoreLayout) -> Path:
        return layout.root / self.raw_path

    def resolve_raw_manifest_path(self, layout: StoreLayout) -> Path | None:
        if self.raw_manifest_path is None:
            return None
        return layout.root / self.raw_manifest_path

    def resolve_patient_metadata_path(self, layout: StoreLayout) -> Path | None:
        if self.patient_metadata_path is None:
            return None
        return layout.root / self.patient_metadata_path

    def resolve_labels_path(self, layout: StoreLayout) -> Path | None:
        if self.labels_path is None:
            return None
        return layout.root / self.labels_path


def load_datasets(registry_dir: Path | None = None) -> dict[str, DatasetSpec]:
    path = (registry_dir or repository_root() / REGISTRY_DIR) / "datasets.toml"
    data = _load_toml(path)
    out: dict[str, DatasetSpec] = {}
    for dataset_id, entry in data.get("datasets", {}).items():
        out[dataset_id] = DatasetSpec(dataset_id=dataset_id, **entry)
    return out


# --------------------------------------------------------------------------
# Task registry
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    benchmark_family: str
    task_type: str
    evaluation_protocol: str
    train_datasets: tuple[str, ...]
    test_datasets: tuple[str, ...]
    canonical_target: str
    raw_target_columns: dict[str, str]
    case_grouping: str
    metrics: tuple[str, ...]
    split_source: str | None = None
    survival_event_field: str | None = None
    survival_time_field: str | None = None
    notes: str = ""


def load_tasks(registry_dir: Path | None = None) -> dict[str, TaskSpec]:
    path = (registry_dir or repository_root() / REGISTRY_DIR) / "tasks.toml"
    data = _load_toml(path)
    out: dict[str, TaskSpec] = {}
    for task_id, entry in data.get("tasks", {}).items():
        entry = dict(entry)
        entry["train_datasets"] = tuple(entry.get("train_datasets", ()))
        entry["test_datasets"] = tuple(entry.get("test_datasets", ()))
        entry["metrics"] = tuple(entry.get("metrics", ()))
        out[task_id] = TaskSpec(task_id=task_id, **entry)
    return out


def validate_tasks(tasks: dict[str, TaskSpec], datasets: dict[str, DatasetSpec]) -> list[str]:
    errors: list[str] = []
    for task_id, task in tasks.items():
        if task.task_type not in VALID_TASK_TYPES:
            errors.append(f"{task_id}: invalid task_type={task.task_type!r}")
        for ds in (*task.train_datasets, *task.test_datasets):
            if ds not in datasets:
                errors.append(f"{task_id}: references unknown dataset_id={ds!r}")
        if task.task_type == "survival":
            if not task.survival_event_field or not task.survival_time_field:
                errors.append(f"{task_id}: survival task must define survival_event_field and survival_time_field")
            if task.evaluation_protocol == "linear_probe_kfold" or task.evaluation_protocol.startswith("eagle"):
                errors.append(f"{task_id}: survival task must not use a classification evaluation_protocol")
        if task.benchmark_family == "external":
            if not task.train_datasets or not task.test_datasets:
                errors.append(f"{task_id}: external task requires both train_datasets and test_datasets")
            elif set(task.train_datasets) & set(task.test_datasets):
                errors.append(f"{task_id}: external task train/test datasets must be disjoint cohorts")
    return errors


# --------------------------------------------------------------------------
# Benchmark manifests
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkManifest:
    benchmark_id: str
    family: str
    status: str
    description: str
    frozen_at: str
    tasks: tuple[str, ...]


def load_benchmarks(registry_dir: Path | None = None) -> dict[str, BenchmarkManifest]:
    path = (registry_dir or repository_root() / REGISTRY_DIR) / "benchmarks.toml"
    data = _load_toml(path)
    out: dict[str, BenchmarkManifest] = {}
    for benchmark_id, entry in data.get("benchmarks", {}).items():
        entry = dict(entry)
        entry["tasks"] = tuple(entry.get("tasks", ()))
        out[benchmark_id] = BenchmarkManifest(benchmark_id=benchmark_id, **entry)
    return out


def validate_benchmarks(benchmarks: dict[str, BenchmarkManifest], tasks: dict[str, TaskSpec]) -> list[str]:
    errors: list[str] = []
    for benchmark_id, manifest in benchmarks.items():
        if not manifest.tasks:
            errors.append(f"{benchmark_id}: manifest declares no tasks")
        for task_id in manifest.tasks:
            if task_id not in tasks:
                errors.append(f"{benchmark_id}: references unknown task_id={task_id!r}")
    return errors


# --------------------------------------------------------------------------
# Representation / model registry
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RepresentationSpec:
    representation_id: str
    condition: str
    tile_backbone: str = ""
    tile_eaf_checkpoint: str = ""
    tile_eaf_checkpoint_original: str | None = None
    tile_eaf_checkpoint_sha256: str = ""
    tile_source_layer: int | None = None
    tile_keep_ratio: float | None = None
    tile_eaf_experiment_id: str | None = None
    tile_eaf_variant_id: str | None = None
    wsi_backbone: str = ""
    wsi_eaf_checkpoint: str = ""
    wsi_eaf_checkpoint_original: str | None = None
    wsi_eaf_checkpoint_sha256: str = ""
    wsi_source_layer: int | None = None
    wsi_keep_ratio: float | None = None
    wsi_eaf_experiment_id: str | None = None
    wsi_eaf_variant_id: str | None = None
    training_dataset: str = ""
    seed: int | None = None
    wsi_trained_with_tile_variant_id: str | None = None
    eval_run_provenance: tuple[str, ...] = field(default_factory=tuple)
    histai_val_best_epoch: int | None = None
    histai_val_slides: int | None = None
    histai_val_loss: float | None = None
    histai_val_cosine: float | None = None
    histai_val_mse: float | None = None
    histai_val_pairwise: float | None = None
    fe_validity: str | None = None
    alias_of: str | None = None
    selection_criterion: str | None = None
    selection_value: float | None = None
    competing_candidates: tuple[str, ...] = field(default_factory=tuple)
    selection_provenance: str | None = None
    downstream_results_used: bool | None = None
    notes: str = ""

    def resolve_wsi_checkpoint(self, layout: StoreLayout) -> Path | None:
        if not self.wsi_eaf_checkpoint:
            return None
        return layout.root / self.wsi_eaf_checkpoint

    def resolve_tile_checkpoint(self, layout: StoreLayout) -> Path | None:
        if not self.tile_eaf_checkpoint:
            return None
        return layout.root / self.tile_eaf_checkpoint


def load_representations(registry_dir: Path | None = None) -> dict[str, RepresentationSpec]:
    path = (registry_dir or repository_root() / REGISTRY_DIR) / "representations.toml"
    data = _load_toml(path)
    out: dict[str, RepresentationSpec] = {}
    for rep_id, entry in data.get("representations", {}).items():
        entry = dict(entry)
        entry["eval_run_provenance"] = tuple(entry.get("eval_run_provenance", ()))
        entry["competing_candidates"] = tuple(entry.get("competing_candidates", ()))
        out[rep_id] = RepresentationSpec(representation_id=rep_id, **entry)
    return out


def validate_representations(representations: dict[str, RepresentationSpec]) -> list[str]:
    errors: list[str] = []
    for rep_id, rep in representations.items():
        if rep.condition not in VALID_CONDITIONS:
            errors.append(f"{rep_id}: invalid condition={rep.condition!r}")
        if rep.condition == "FE" and rep.fe_validity is None:
            errors.append(f"{rep_id}: condition=FE requires an explicit fe_validity")
        if rep.fe_validity is not None and rep.fe_validity not in VALID_FE_VALIDITY:
            errors.append(f"{rep_id}: invalid fe_validity={rep.fe_validity!r}")
        if rep.alias_of and rep.alias_of not in representations:
            errors.append(f"{rep_id}: alias_of references unknown representation_id={rep.alias_of!r}")
        # Representation fairness (Section 4): an EE representation must resolve
        # to the exact paired tile checkpoint its WSI checkpoint was trained
        # with (distill_wsi_titan.py's own config.tile_input_root/tile_input_variant),
        # never a different/mismatched tile checkpoint supplied by accident.
        if rep.condition == "EE" and rep.wsi_trained_with_tile_variant_id:
            if rep.tile_eaf_variant_id != rep.wsi_trained_with_tile_variant_id:
                errors.append(
                    f"{rep_id}: condition=EE but declared tile_eaf_variant_id={rep.tile_eaf_variant_id!r} "
                    f"does not match wsi_trained_with_tile_variant_id={rep.wsi_trained_with_tile_variant_id!r} "
                    "(the tile checkpoint the WSI checkpoint was actually trained against)"
                )
    return errors


def validate_representation_pairing(representation: RepresentationSpec, tile_variant_id: str | None) -> None:
    """Raise if `tile_variant_id` (the tile checkpoint a caller is about to
    pair with `representation`) does not match the paired tile checkpoint the
    WSI-EAF checkpoint was actually trained against. Use this at dispatch time
    (e.g. in run_benchmark.py) in addition to the static registry check in
    `validate_representations`, so a caller cannot override the pairing with
    an arbitrary --tile-input-root."""
    if representation.condition != "EE":
        return
    expected = representation.wsi_trained_with_tile_variant_id
    if expected is None:
        return
    if tile_variant_id != expected:
        raise ValueError(
            f"representation={representation.representation_id!r} (condition=EE) was trained against "
            f"tile variant {expected!r}, but tile_variant_id={tile_variant_id!r} was requested. "
            "Refusing to evaluate an EE checkpoint against a different tile encoder than it was distilled with."
        )


def resolve_eaf_final(representations: dict[str, RepresentationSpec]) -> str | None:
    """Returns the representation_id `eaf_final` resolves to, or None if
    unresolved. Never infers this from downstream benchmark results -- only
    an explicit `[representations.eaf_final]` entry with a recorded
    `selection_criterion`/`selection_provenance` resolves it."""
    final = representations.get("eaf_final")
    if final is None:
        return None
    if not final.selection_criterion or not final.selection_provenance:
        raise ValueError(
            "representations.eaf_final is declared but missing selection_criterion/"
            "selection_provenance; refusing to treat it as resolved."
        )
    if final.downstream_results_used is not False:
        raise ValueError(
            "representations.eaf_final must explicitly set downstream_results_used = false; "
            f"got {final.downstream_results_used!r}. Refusing to treat it as resolved."
        )
    return final.alias_of or final.representation_id


def verify_eaf_final_checkpoint_hashes(
    layout: StoreLayout, representations: dict[str, RepresentationSpec]
) -> str:
    """Strict readiness check (Phase 2B, Section 7): builds on
    `resolve_eaf_final` rather than duplicating its enforcement, then adds
    the check `resolve_eaf_final` alone cannot make -- that the ACTUAL bytes
    on disk for eaf_final's checkpoints are the frozen tile-EAF=src02_keep15
    and WSI-EAF=src01_keep15 checkpoints, not merely a registry entry or a
    directory that happens to exist.

    A cache/checkpoint directory merely existing must never imply READY:
    this recomputes sha256 from the live file and compares it against the
    representation's own registered `*_checkpoint_sha256`, and separately
    refuses if eaf_final resolves to any wsi_eaf_variant_id other than
    'src01_keep15' (e.g. a src00_keep15 WSI-EAF checkpoint must NEVER be
    silently accepted as eaf_final) or any tile_eaf_variant_id other than
    'src02_keep15'.

    Returns the resolved representation_id on success. Raises ValueError on
    any failure (unresolved, wrong variant, missing checkpoint, hash
    mismatch).
    """
    resolved_id = resolve_eaf_final(representations)
    if resolved_id is None:
        raise ValueError("eaf_final is unresolved; cannot verify checkpoint hashes")
    rep = representations[resolved_id]

    if rep.wsi_eaf_variant_id != "src01_keep15":
        raise ValueError(
            f"eaf_final resolved to representation {resolved_id!r} with "
            f"wsi_eaf_variant_id={rep.wsi_eaf_variant_id!r}, not the frozen WSI-EAF "
            "'src01_keep15'. Refusing: a src00_keep15 (or any other) WSI-EAF checkpoint "
            "must never be silently accepted as eaf_final."
        )
    if rep.tile_eaf_variant_id != "src02_keep15":
        raise ValueError(
            f"eaf_final resolved to representation {resolved_id!r} with "
            f"tile_eaf_variant_id={rep.tile_eaf_variant_id!r}, not the frozen Tile-EAF "
            "'src02_keep15'. Refusing."
        )

    import hashlib

    for ckpt_field, hash_field in (
        ("tile_eaf_checkpoint", "tile_eaf_checkpoint_sha256"),
        ("wsi_eaf_checkpoint", "wsi_eaf_checkpoint_sha256"),
    ):
        rel = getattr(rep, ckpt_field, "") or ""
        expected_hash = getattr(rep, hash_field, "") or ""
        if not rel or not expected_hash:
            raise ValueError(
                f"eaf_final representation {resolved_id!r} is missing {ckpt_field}/{hash_field}; "
                "cannot verify checkpoint provenance."
            )
        path = layout.root / rel
        if not path.exists():
            raise ValueError(f"eaf_final checkpoint does not resolve on disk: {path}")
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        actual_hash = h.hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(
                f"eaf_final checkpoint provenance MISMATCH for {ckpt_field}: registry expects "
                f"sha256={expected_hash}, disk has sha256={actual_hash} (path={path}). Refusing "
                "to treat eaf_final as READY."
            )
    return resolved_id


# --------------------------------------------------------------------------
# Legacy cache path resolution (Section F)
# --------------------------------------------------------------------------


def resolve_legacy_teacher_cache_dir(
    layout: StoreLayout, dataset: DatasetSpec, representation: RepresentationSpec
) -> Path | None:
    """Resolve the existing on-disk cache directory for a (dataset,
    representation) pair, under the *legacy* addressing scheme
    (`caches/wsi_eaf/<cache_key>/<pair>/<cohort>/`), without moving anything.
    Returns None if the dataset/representation don't carry enough legacy
    metadata to resolve (e.g. a representation that has no cache yet)."""
    if dataset.cache_key is None:
        return None
    if representation.condition == "FF":
        pair_dir = "titan"
    else:
        pair_dir = representation.wsi_eaf_variant_id or representation.representation_id
    base = layout.caches / "wsi_eaf" / dataset.cache_key / pair_dir
    if dataset.cache_cohort:
        return base / dataset.cache_cohort
    return base


def resolve_legacy_tile_cache_dir(
    layout: StoreLayout, dataset: DatasetSpec, representation: RepresentationSpec
) -> Path | None:
    if dataset.cache_key is None or not representation.tile_eaf_variant_id:
        return None
    encoder_dir = f"{representation.tile_backbone}__pruned_{representation.tile_eaf_variant_id}"
    base = layout.caches / "tile_eaf" / dataset.cache_key / encoder_dir
    if dataset.cache_cohort:
        return base / dataset.cache_cohort
    return base


# --------------------------------------------------------------------------
# Aggregate load + validate
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MetadataRegistry:
    datasets: dict[str, DatasetSpec]
    tasks: dict[str, TaskSpec]
    benchmarks: dict[str, BenchmarkManifest]
    representations: dict[str, RepresentationSpec]
    errors: tuple[str, ...]

    @property
    def is_valid(self) -> bool:
        return not self.errors


def load_and_validate(registry_dir: Path | None = None) -> MetadataRegistry:
    datasets = load_datasets(registry_dir)
    tasks = load_tasks(registry_dir)
    benchmarks = load_benchmarks(registry_dir)
    representations = load_representations(registry_dir)

    errors: list[str] = []
    errors += validate_tasks(tasks, datasets)
    errors += validate_benchmarks(benchmarks, tasks)
    errors += validate_representations(representations)

    return MetadataRegistry(
        datasets=datasets,
        tasks=tasks,
        benchmarks=benchmarks,
        representations=representations,
        errors=tuple(errors),
    )
