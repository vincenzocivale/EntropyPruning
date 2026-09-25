"""Standardized result/prediction artifact schema + run provenance (Phase 2A, Section 7).

Every evaluator (external, PathoBench classification, PathoBench survival)
writes predictions in one of the two row schemas here, and a `RunProvenance`
record alongside metrics -- metrics are stored separately from raw
predictions, never interleaved in the same file.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CLASSIFICATION_FIELDS = (
    "benchmark_id", "task_id", "representation_id", "checkpoint_provenance",
    "slide_uid", "case_id", "patient_id", "fold", "split", "seed",
    "y_true", "y_score", "y_pred",
)

SURVIVAL_FIELDS = (
    "benchmark_id", "task_id", "representation_id", "checkpoint_provenance",
    "slide_uid", "case_id", "patient_id", "fold", "split", "seed",
    "event", "time", "risk_score",
)


@dataclass(frozen=True)
class ClassificationPredictionRow:
    benchmark_id: str
    task_id: str
    representation_id: str
    checkpoint_provenance: str
    slide_uid: str
    case_id: str
    patient_id: str
    fold: str
    split: str
    seed: int
    y_true: str
    y_score: float
    y_pred: str | None = None

    def as_row(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SurvivalPredictionRow:
    benchmark_id: str
    task_id: str
    representation_id: str
    checkpoint_provenance: str
    slide_uid: str
    case_id: str
    patient_id: str
    fold: str
    split: str
    seed: int
    event: int
    time: float
    risk_score: float

    def as_row(self) -> dict[str, Any]:
        return asdict(self)


def sha256_of_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_of_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git_commit(repo_root: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True,
            capture_output=True, check=True, timeout=5,
        ).stdout.strip()
    except Exception:
        return None


@dataclass(frozen=True)
class RunProvenance:
    """One record per evaluation run, stored as run_provenance.json next to
    (but never mixed into) the prediction rows and the metrics file."""
    schema: str = "eaf.wsi_eval_run.v1"
    benchmark_id: str = ""
    task_id: str = ""
    representation_id: str = ""
    git_commit: str | None = None
    benchmark_manifest_hash: str | None = None
    task_definition_hash: str | None = None
    representation_checkpoint_hashes: dict[str, str | None] = field(default_factory=dict)
    split_identity_hash: str | None = None
    timestamp_utc: str = ""
    command: str = ""
    config: dict[str, Any] = field(default_factory=dict)

    def write(self, directory: Path) -> Path:
        """Write this provenance record as run_provenance.json inside
        `directory` (created if needed), alongside -- never mixed into --
        that run's prediction rows / metrics file. Returns the written path."""
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "run_provenance.json"
        path.write_text(json.dumps(asdict(self), indent=2, default=str))
        return path

    @classmethod
    def build_minimal(
        cls,
        *,
        repo_root: Path,
        benchmark_id: str = "",
        task_id: str = "",
        representation_id: str = "",
        evaluator: str = "",
        aggregation_method: str = "",
        classifier_spec: dict[str, Any] | None = None,
        checkpoint_paths: dict[str, str | Path | None] | None = None,
        split_path: Path | None = None,
        command: str = "",
        config: dict[str, Any] | None = None,
    ) -> "RunProvenance":
        """Alternate constructor for call sites (e.g. run_benchmark.py's
        dict-shaped plan, evaluate_wsi_downstream.py's argparse Namespace)
        that don't have the dataclass-typed benchmark/task/representation
        objects `build()` expects -- computes the same checkpoint-hash /
        split-hash / git-commit provenance from plain paths instead, so both
        execution paths (run_benchmark.py's JSON output and
        evaluate_wsi_downstream.py's CSV output) emit the same
        `eaf.wsi_eval_run.v1` schema (Section 8: unify result provenance)."""
        ckpt_hashes: dict[str, str | None] = {}
        for name, path in (checkpoint_paths or {}).items():
            ckpt_hashes[name] = sha256_of_file(Path(path)) if path else None
        split_hash = sha256_of_file(Path(split_path)) if split_path else None
        cfg = dict(config or {})
        if classifier_spec:
            cfg["classifier_spec"] = classifier_spec
        if aggregation_method:
            cfg["aggregation_method"] = aggregation_method
        if evaluator:
            cfg["evaluator"] = evaluator
        return cls(
            benchmark_id=benchmark_id,
            task_id=task_id,
            representation_id=representation_id,
            git_commit=_git_commit(repo_root),
            representation_checkpoint_hashes=ckpt_hashes,
            split_identity_hash=split_hash,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            command=command,
            config=cfg,
        )

    @classmethod
    def build(
        cls,
        *,
        repo_root: Path,
        benchmark_id: str,
        task_id: str,
        representation_id: str,
        benchmark_manifest: Any,
        task: Any,
        representation: Any,
        layout,
        split_source: str | None,
        command: str,
        config: dict[str, Any],
    ) -> "RunProvenance":
        manifest_hash = sha256_of_text(json.dumps(asdict(benchmark_manifest), sort_keys=True, default=str))
        task_hash = sha256_of_text(json.dumps(asdict(task), sort_keys=True, default=str))
        ckpt_hashes = {}
        for field_name in ("tile_eaf_checkpoint", "wsi_eaf_checkpoint"):
            rel = getattr(representation, field_name, "") or ""
            ckpt_hashes[field_name] = sha256_of_file(layout.root / rel) if rel else None
        split_hash = None
        if split_source:
            split_path = layout.root / split_source
            split_hash = sha256_of_file(split_path)
        return cls(
            benchmark_id=benchmark_id,
            task_id=task_id,
            representation_id=representation_id,
            git_commit=_git_commit(repo_root),
            benchmark_manifest_hash=manifest_hash,
            task_definition_hash=task_hash,
            representation_checkpoint_hashes=ckpt_hashes,
            split_identity_hash=split_hash,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            command=command,
            config=config,
        )
