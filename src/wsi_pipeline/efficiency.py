"""wsi_efficiency_v1 -- FF / EF / EE compute-efficiency benchmark infrastructure.

Structurally separate from ``results/wsi_evaluation`` (external_v1). This
module is schema/harness code: it defines the per-slide metrics contract,
the representation-arm resolution (checkpoint + config per arm), token
accounting math, the timing/memory measurement protocol, a hard GPU-collision
guard, and scaling-analysis summary generation. No GPU inference is invoked
by importing or unit-testing this module.

Representation IDs (see docs at top of configs/registry/representations.toml
for the FF/EF/EE condition vocabulary this benchmark reuses):
  - full_tile__full_wsi  (FF): full CONCH v1.5 tile embeddings -> full TITAN.
    Retention is fixed at 1.0 for both stages (no pruning anywhere).
  - tile_eaf__full_wsi   (EF): Tile-EAF src02_keep15 pruned tile embeddings
    fed into the *unmodified* TITAN adapter. Architecturally valid: TITAN's
    own code path (see scripts/features/cache_wsi_teacher.py) reads tile
    embeddings straight from any 768-d (coords, tile_embeddings) cache --
    it does not care whether the source was CONCH v1.5's full output or
    Tile-EAF's pruned output. The WSI stage therefore also has retention 1.0
    (TITAN itself performs no additional pruning); only the tile stage is
    pruned. This is a real, directly runnable code path (rerun
    cache_wsi_teacher.py pointed at the Tile-EAF cache instead of the full
    CONCH cache), not a hypothetical.
  - eaf_final            (EE): Tile-EAF src02_keep15 -> WSI-EAF src01_keep15.
    Both stages measured live; retention for each is read from the actual
    checkpoint config / runtime token counts, never hardcoded.
"""

from __future__ import annotations

import json
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Iterator, Sequence

import pandas as pd

# ---------------------------------------------------------------------------
# Representation arm resolution
# ---------------------------------------------------------------------------

#: The only two frozen checkpoints this benchmark is ever allowed to use.
#: src00_keep15 (WSI-EAF) is a REJECTED candidate (see representations.toml
#: eaf_final selection notes) and must never be substituted here.
VALID_TILE_EAF_VARIANT = "src02_keep15"
VALID_WSI_EAF_VARIANT = "src01_keep15"
FORBIDDEN_WSI_EAF_VARIANTS = {"src00_keep15"}

REPRESENTATION_IDS = ("full_tile__full_wsi", "tile_eaf__full_wsi", "eaf_final")


@dataclass(frozen=True)
class RepresentationArm:
    representation_id: str
    condition: str  # "FF" | "EF" | "EE"
    tile_backbone: str
    wsi_backbone: str
    tile_eaf_checkpoint: str | None
    tile_eaf_checkpoint_sha256: str | None
    wsi_eaf_checkpoint: str | None
    wsi_eaf_checkpoint_sha256: str | None
    tile_retention_fixed: float | None  # None => must be measured at runtime
    wsi_retention_fixed: float | None  # None => must be measured at runtime


def resolve_representation_arm(
    representation_id: str,
    *,
    eaf_wsi_root: Path,
) -> RepresentationArm:
    """Resolve a representation_id to its checkpoint paths/config.

    Raises ValueError for any representation_id outside REPRESENTATION_IDS,
    and raises explicitly if resolution would touch a forbidden checkpoint
    (defense in depth alongside the registry itself).
    """
    if representation_id == "full_tile__full_wsi":
        return RepresentationArm(
            representation_id=representation_id,
            condition="FF",
            tile_backbone="conch_v15",
            wsi_backbone="titan",
            tile_eaf_checkpoint=None,
            tile_eaf_checkpoint_sha256=None,
            wsi_eaf_checkpoint=None,
            wsi_eaf_checkpoint_sha256=None,
            tile_retention_fixed=1.0,
            wsi_retention_fixed=1.0,
        )

    if representation_id == "tile_eaf__full_wsi":
        tile_ckpt = eaf_wsi_root / "checkpoints/frozen/conch15_titan/tile_eaf/src02_keep15/best.pt"
        return RepresentationArm(
            representation_id=representation_id,
            condition="EF",
            tile_backbone="conch_v15",
            wsi_backbone="titan",
            tile_eaf_checkpoint=str(tile_ckpt),
            tile_eaf_checkpoint_sha256=(
                "f5144983030a28a94dc3638ad3d6096c3a97a80a7c24eaf7a2504c534065b13b"
            ),
            wsi_eaf_checkpoint=None,
            wsi_eaf_checkpoint_sha256=None,
            tile_retention_fixed=None,  # measured from real runtime pruning
            wsi_retention_fixed=1.0,  # full TITAN, no additional pruning
        )

    if representation_id == "eaf_final":
        tile_ckpt = eaf_wsi_root / "checkpoints/frozen/conch15_titan/tile_eaf/src02_keep15/best.pt"
        wsi_ckpt = eaf_wsi_root / "checkpoints/frozen/conch15_titan/wsi_eaf/src01_keep15/best.pt"
        return RepresentationArm(
            representation_id=representation_id,
            condition="EE",
            tile_backbone="conch_v15",
            wsi_backbone="titan",
            tile_eaf_checkpoint=str(tile_ckpt),
            tile_eaf_checkpoint_sha256=(
                "f5144983030a28a94dc3638ad3d6096c3a97a80a7c24eaf7a2504c534065b13b"
            ),
            wsi_eaf_checkpoint=str(wsi_ckpt),
            wsi_eaf_checkpoint_sha256=(
                "507d480e09fb97c38d71402256cb12505623b4658ec64bed8f1b4faa0414be04"
            ),
            tile_retention_fixed=None,
            wsi_retention_fixed=None,
        )

    raise ValueError(
        f"Unknown representation_id={representation_id!r}; must be one of {REPRESENTATION_IDS}"
    )


def assert_checkpoint_variant_is_allowed(variant_id: str, family: str) -> None:
    """Defense-in-depth: src00_keep15 (WSI-EAF) must never be used here."""
    if family == "wsi_eaf" and variant_id in FORBIDDEN_WSI_EAF_VARIANTS:
        raise ValueError(
            f"variant_id={variant_id!r} is a rejected candidate (see representations.toml "
            "eaf_final selection notes) and must never be used for wsi_efficiency_v1"
        )


def verify_checkpoint(path: Path, expected_sha256: str) -> str:
    """Compute sha256 of `path` and assert it matches `expected_sha256`.

    Fails loudly (raises) rather than silently on a missing file or hash
    mismatch -- required by the "invalid/missing checkpoint handling" test.
    """
    import hashlib

    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f"Checksum mismatch for {path}: expected {expected_sha256}, got {actual}"
        )
    return actual


# ---------------------------------------------------------------------------
# Per-slide metrics schema
# ---------------------------------------------------------------------------

PER_SLIDE_METRICS_FIELDS: tuple[str, ...] = (
    "slide_id",
    "n_tiles",
    "representation",
    "tile_latency_seconds",
    "wsi_latency_seconds",
    "end_to_end_latency_seconds",
    "tile_throughput",
    "wsi_throughput",
    "peak_cuda_allocated_mb",
    "peak_cuda_reserved_mb",
    "tile_tokens_before",
    "tile_tokens_after",
    "wsi_tokens_before",
    "wsi_tokens_after",
    "tile_retention_ratio",
    "wsi_retention_ratio",
    "overall_token_retention",
    # FLOP/MAC estimation is designed but only populated when a supported
    # dependency (fvcore/ptflops/thop) is importable; otherwise left as None
    # and flagged via flop_estimation_supported=False.
    "estimated_tile_flops",
    "estimated_wsi_flops",
    "flop_estimation_supported",
)


@dataclass
class PerSlideMetrics:
    slide_id: str
    n_tiles: int
    representation: str
    tile_latency_seconds: float
    wsi_latency_seconds: float
    end_to_end_latency_seconds: float
    tile_throughput: float
    wsi_throughput: float
    peak_cuda_allocated_mb: float
    peak_cuda_reserved_mb: float
    tile_tokens_before: int
    tile_tokens_after: int
    wsi_tokens_before: int
    wsi_tokens_after: int
    tile_retention_ratio: float
    wsi_retention_ratio: float
    overall_token_retention: float
    estimated_tile_flops: float | None = None
    estimated_wsi_flops: float | None = None
    flop_estimation_supported: bool = False

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def validate_per_slide_record(record: dict) -> None:
    """Raise ValueError if `record` is missing a required field or has the
    wrong type for a numeric field."""
    missing = [name for name in PER_SLIDE_METRICS_FIELDS if name not in record]
    if missing:
        raise ValueError(f"per-slide metrics record missing fields: {missing}")
    numeric_fields = (
        "n_tiles",
        "tile_latency_seconds",
        "wsi_latency_seconds",
        "end_to_end_latency_seconds",
        "tile_throughput",
        "wsi_throughput",
        "peak_cuda_allocated_mb",
        "peak_cuda_reserved_mb",
        "tile_tokens_before",
        "tile_tokens_after",
        "wsi_tokens_before",
        "wsi_tokens_after",
        "tile_retention_ratio",
        "wsi_retention_ratio",
        "overall_token_retention",
    )
    for name in numeric_fields:
        value = record[name]
        if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"field {name!r} must be numeric, got {type(value)}: {value!r}")


# ---------------------------------------------------------------------------
# Token accounting
# ---------------------------------------------------------------------------


def retention_ratio(tokens_before: int, tokens_after: int) -> float:
    if tokens_before <= 0:
        raise ValueError("tokens_before must be positive")
    if tokens_after < 0 or tokens_after > tokens_before:
        raise ValueError("tokens_after must be in [0, tokens_before]")
    return tokens_after / tokens_before


def overall_retention(tile_retention: float, wsi_retention: float) -> float:
    """Combined end-to-end token retention across both stages.

    Modeled as the product of the two stage-level ratios: the WSI stage
    operates on whatever tokens survived the tile stage, so its own ratio is
    already relative to its (possibly pruned) input -- the end-to-end
    fraction of ORIGINAL tile tokens that survive to the final WSI
    representation is tile_retention * wsi_retention.
    """
    for value, name in ((tile_retention, "tile_retention"), (wsi_retention, "wsi_retention")):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {value}")
    return tile_retention * wsi_retention


def expected_retention_semantics(representation_id: str) -> dict:
    """What retention SHOULD look like for each arm, per spec section 7.

    Returns fixed values where the spec fixes them (None means "must be
    measured at runtime, no fixed expectation").
    """
    if representation_id == "full_tile__full_wsi":
        return {"tile_retention_fixed": 1.0, "wsi_retention_fixed": 1.0}
    if representation_id == "tile_eaf__full_wsi":
        return {"tile_retention_fixed": None, "wsi_retention_fixed": 1.0}
    if representation_id == "eaf_final":
        return {"tile_retention_fixed": None, "wsi_retention_fixed": None}
    raise ValueError(f"Unknown representation_id={representation_id!r}")


# ---------------------------------------------------------------------------
# GPU-collision guard
# ---------------------------------------------------------------------------


class GPUBusyError(RuntimeError):
    pass


def list_gpu_compute_processes() -> list[dict]:
    """Query `nvidia-smi --query-compute-apps` for currently running GPU jobs.

    Returns [] if nvidia-smi is unavailable or errors (treated as "cannot
    verify" upstream -- callers should decide whether that is fatal).
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    processes = []
    for line in result.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        pid, name, mem = parts
        processes.append({"pid": pid, "process_name": name, "used_memory_mib": mem})
    return processes


def assert_gpu_is_free(*, allow_pids: Sequence[str] = ()) -> None:
    """Hard safety check: refuse to start if any OTHER process is using the GPU.

    Raises GPUBusyError with a clear message naming the offending process(es).
    This is a real, callable safety feature -- the entrypoint calls it before
    any timed measurement, and --dry-run also calls it (but only reports the
    result, never overriding it to proceed under real conditions).
    """
    processes = [p for p in list_gpu_compute_processes() if p["pid"] not in set(allow_pids)]
    if processes:
        details = "; ".join(f"pid={p['pid']} name={p['process_name']} mem={p['used_memory_mib']}MiB" for p in processes)
        raise GPUBusyError(
            "Refusing to start wsi_efficiency_v1: GPU is already in use by another process. "
            f"Detected: {details}. Wait for it to finish before running the real benchmark."
        )


# ---------------------------------------------------------------------------
# Timing / memory measurement protocol (harness scaffolding, no GPU calls
# happen unless the caller actually runs a model on a CUDA tensor).
# ---------------------------------------------------------------------------


@dataclass
class TimingConfig:
    warmup_runs: int = 2
    measured_runs: int = 5
    seed: int = 42


@contextmanager
def timed_section(sync_fn=None) -> Iterator[dict]:
    """Context manager timing a code block, calling `sync_fn` (typically
    torch.cuda.synchronize) immediately before/after if provided."""
    record: dict = {}
    if sync_fn is not None:
        sync_fn()
    start = time.perf_counter()
    try:
        yield record
    finally:
        if sync_fn is not None:
            sync_fn()
        record["elapsed_seconds"] = time.perf_counter() - start


def median_and_dispersion(values: Sequence[float]) -> dict:
    if not values:
        raise ValueError("values must be non-empty")
    series = pd.Series(values)
    return {
        "median": float(series.median()),
        "p25": float(series.quantile(0.25)),
        "p75": float(series.quantile(0.75)),
        "iqr": float(series.quantile(0.75) - series.quantile(0.25)),
        "n": int(len(series)),
    }


def collect_environment_info() -> dict:
    """Record software/hardware environment for provenance/environment.json."""
    info: dict = {}
    try:
        import torch

        info["python_version"] = subprocess.run(
            ["python", "--version"], capture_output=True, text=True
        ).stdout.strip()
        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
    except ImportError:
        info["torch_version"] = None
        info["cuda_version"] = None
        info["cuda_available"] = False
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        info["gpu_query_raw"] = gpu.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        info["gpu_query_raw"] = None
    return info


# Memory-measurement convention (documented, applied uniformly to all 3
# arms): checkpoint/weight loading happens BEFORE the timed+memory-measured
# region starts. torch.cuda.reset_peak_memory_stats() is called immediately
# after weights are loaded and moved to device, and only the forward pass(es)
# over the (already-loaded) tile/WSI stage are included in both the timed
# window and the peak-memory window.
MEMORY_PROTOCOL_CONVENTION = "weights_preloaded_forward_only"


# ---------------------------------------------------------------------------
# FLOP/MAC estimation support detection
# ---------------------------------------------------------------------------


def detect_flop_estimation_support() -> dict:
    for name in ("fvcore", "ptflops", "thop"):
        try:
            __import__(name)
            return {"supported": True, "library": name}
        except ImportError:
            continue
    return {
        "supported": False,
        "library": None,
        "reason": "no FLOP/MAC estimation dependency (fvcore/ptflops/thop) is installed",
    }


# ---------------------------------------------------------------------------
# Scaling analysis (operates on a per_slide_metrics dataframe; testable with
# synthetic data, no real measurements required).
# ---------------------------------------------------------------------------

N_TILES_QUARTILE_LABELS = ["Q1_small", "Q2_medium", "Q3_large", "Q4_very_large"]


def stratify_by_n_tiles_quartile(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    try:
        out["n_tiles_quartile"] = pd.qcut(
            out["n_tiles"], q=4, labels=N_TILES_QUARTILE_LABELS, duplicates="drop"
        )
    except ValueError:
        ranks = out["n_tiles"].rank(method="first", pct=True)
        out["n_tiles_quartile"] = pd.cut(
            ranks, bins=4, labels=N_TILES_QUARTILE_LABELS, include_lowest=True
        )
    return out


def summarize_by_quartile(df: pd.DataFrame, metric_columns: Sequence[str]) -> pd.DataFrame:
    stratified = stratify_by_n_tiles_quartile(df)
    grouped = stratified.groupby(["representation", "n_tiles_quartile"], observed=True)
    rows = []
    for (representation, quartile), group in grouped:
        row = {"representation": representation, "n_tiles_quartile": quartile, "n_slides": len(group)}
        for column in metric_columns:
            if column not in group:
                continue
            stats = median_and_dispersion(group[column].tolist())
            row[f"{column}_median"] = stats["median"]
            row[f"{column}_p25"] = stats["p25"]
            row[f"{column}_p75"] = stats["p75"]
        rows.append(row)
    return pd.DataFrame(rows)


def fit_scaling_relationship(df: pd.DataFrame, *, x_column: str = "n_tiles", y_column: str) -> dict:
    """Simple linear regression y = slope * x + intercept per representation."""
    results = {}
    for representation, group in df.groupby("representation"):
        x = group[x_column].to_numpy(dtype=float)
        y = group[y_column].to_numpy(dtype=float)
        if len(x) < 2 or x.std() == 0:
            results[representation] = {"slope": None, "intercept": None, "r2": None, "n": len(x)}
            continue
        slope, intercept = _ols_1d(x, y)
        y_pred = slope * x + intercept
        ss_res = float(((y - y_pred) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
        results[representation] = {
            "slope": float(slope),
            "intercept": float(intercept),
            "r2": r2,
            "n": int(len(x)),
        }
    return results


def _ols_1d(x, y) -> tuple[float, float]:
    import numpy as np

    x_mean, y_mean = x.mean(), y.mean()
    denom = ((x - x_mean) ** 2).sum()
    if denom == 0:
        return 0.0, float(y_mean)
    slope = ((x - x_mean) * (y - y_mean)).sum() / denom
    intercept = y_mean - slope * x_mean
    return float(slope), float(intercept)
