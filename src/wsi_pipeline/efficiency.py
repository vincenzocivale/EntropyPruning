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


# ---------------------------------------------------------------------------
# wsi_baselines_v1 timing arms: (method, knob, eaf setting, readout) x profile
# ---------------------------------------------------------------------------
#
# Arm ids follow the wsi_baselines_v1 contract: ``full__<eaf>__<readout>`` for the
# dense pipelines and ``bl__<method>__<knob>__<eaf>__<readout>`` for selectors.
# The legacy FF/EF/EE ids map onto the dense ids, so the original 3-arm benchmark
# is the special case method=full. An optional ``@<profile>`` suffix picks the
# execution profile; ``full_opt`` == ``full__none__titan@opt``.

EAF_SETTINGS = ("none", "tile", "tile_wsi")
READOUTS = ("titan", "meanpool", "mil", "longnet")  # mil: per-task trained MIL aggregator (tc_ssa); longnet: gigapath_flash
#: eaf setting -> legacy representation id whose frozen checkpoints it uses.
EAF_TO_REPRESENTATION = {"none": "full_tile__full_wsi", "tile": "tile_eaf__full_wsi", "tile_wsi": "eaf_final"}
LEGACY_ARM_ALIASES = {
    "FF": "full__none__titan", "full_tile__full_wsi": "full__none__titan", "full": "full__none__titan",
    "EF": "full__tile__titan", "tile_eaf__full_wsi": "full__tile__titan",
    "EE": "full__tile_wsi__titan", "eaf_final": "full__tile_wsi__titan", "eaf_keep15": "full__tile_wsi__titan",
    "full_opt": "full__none__titan@opt",
}
#: Selection from coordinates only -> only the selected tiles are encoded.
COORD_SELECTORS = {"random_k", "grid"}
#: Selection on full-encoder tile features -> every tile is encoded first.
FEATURE_SELECTORS = {"ttis"}
#: Low-cost pre-pass (own WSI read) picks tiles before CONCH encoding: eagle (CTransPath + CHIEF) and cluster_k
#: (Yottixel: mean RGB at 5x of every tile -> mosaic k-means). The read is reported in selector_read_seconds.
PREPASS_SELECTORS = {"eagle", "cluster_k"}
#: Original EAGLE: knob suffix ``_virchow2`` (e.g. ``k25_virchow2``) = the k selected 2-MPP/224-px tiles themselves
#: are re-encoded by Virchow2 (class token) and mean-pooled; plain ``k25`` = zoom-in + Tile-EAF + WSI-EAF (tile_wsi).
EAGLE_VIRCHOW2 = "virchow2"


#: EAGLE + Tile-EAF on EAGLE's own re-encoder (user request 2026-10-19): knob suffix ``_virchow2eaf``
#: (``k25_virchow2eaf``) = the same k selected 2-MPP/224-px tiles, encoded by the Virchow2 Tile-EAF student
#: (forecaster-guided token pruning + LoRA, ``resolve_virchow2_eaf``) instead of the full Virchow2, class tokens mean-pooled.
EAGLE_VIRCHOW2_EAF = "virchow2eaf"

#: (eaf, readout) allowed per eagle variant: ``virchow2`` = original (Virchow2), ``virchow2eaf`` = Virchow2 Tile-EAF,
#: ``conch`` = +EAF through the CONCH pipeline (CHIEF top-k -> zoom-in -> Tile-EAF -> WSI-EAF).
EAGLE_SETTINGS = {"virchow2": ("none", "meanpool"), "virchow2eaf": ("tile", "meanpool"), "conch": ("tile_wsi", "titan")}

#: Frozen Virchow2 Tile-EAF student (same layout as the CONCH one under checkpoints/frozen/conch15_titan/tile_eaf):
#: Stage-2 ``tile_joint_source_keep_virchow2/src02_keep15`` (prune layer 2, keep 15%) and its Stage-1 forecaster.
VIRCHOW2_EAF_CKPT = "checkpoints/frozen/virchow2/tile_eaf/src02_keep15/best.pt"
VIRCHOW2_EAF_CKPT_SHA256 = "b530eb82f2cc40b3d81f1542ce49cc9cd5fd5ed8ccb7a99be659eb5a2a6daf25"
VIRCHOW2_EAF_FORECASTER = "checkpoints/frozen/virchow2/tile_eaf/src02_keep15/forecaster.pt"
VIRCHOW2_EAF_FORECASTER_SHA256 = "bfd0e082a4f4deb36e9b71de3d1f23deae936ca48025b6456ec272495192825a"


def eagle_variant(method: str, knob: str) -> str | None:
    """``virchow2`` | ``virchow2eaf`` | ``conch`` for method eagle, else None (knob tokens are ``_``-separated)."""
    if method != "eagle":
        return None
    parts = str(knob or "").split("_")
    return "virchow2eaf" if EAGLE_VIRCHOW2_EAF in parts else "virchow2" if EAGLE_VIRCHOW2 in parts else "conch"


def is_eagle_virchow2(method: str, knob: str) -> bool:
    return eagle_variant(method, knob) == "virchow2"


def is_eagle_lowres(method: str, knob: str) -> bool:
    """Original EAGLE and EAGLE + Virchow2 Tile-EAF re-encode the pre-pass's own 2-MPP tiles (no 20x zoom-in)."""
    return eagle_variant(method, knob) in ("virchow2", "virchow2eaf")


def resolve_virchow2_eaf(eaf_wsi_root: Path) -> dict:
    """Checkpoint paths + pinned sha256 of the Virchow2 Tile-EAF student (verify with ``verify_checkpoint``)."""
    root = Path(eaf_wsi_root)
    return {"tile_eaf_checkpoint": str(root / VIRCHOW2_EAF_CKPT), "tile_eaf_checkpoint_sha256": VIRCHOW2_EAF_CKPT_SHA256,
            "forecaster_checkpoint": str(root / VIRCHOW2_EAF_FORECASTER),
            "forecaster_checkpoint_sha256": VIRCHOW2_EAF_FORECASTER_SHA256}
#: EAF ablations (src/models/wsi/token_baselines.py): every tile encoded, frozen vanilla TITAN prunes its tokens
#: after WSI-EAF's prune block; knob ``r<keep ratio>[_s<seed>]``; the scorer runs in the timed TITAN call.
#: method -> (allowed eaf settings, allowed readouts).
TOKEN_METHODS = ("cls_topk", "rand_tok")
OWN_PIPELINE_METHODS = {m: (("none", "tile"), ("titan",)) for m in TOKEN_METHODS}
#: TC-SSA (arXiv:2603.01143, src/wsi_pipeline/tc_ssa.py): original only; every native tile (2x2 split of the 20x tiles,
#: 256 px @ 0.5 MPP) UNI-encoded (its official MIL features), then the 32-slot aggregator + MIL head. Timed with a
#: randomly initialised model of the official size (cost is weight-independent).
OWN_PIPELINE_METHODS["tc_ssa"] = (("none",), ("mil",))
#: GigaPath-Flash, original only (no Tile-/WSI-EAF exists for its encoders): knob ``all``, every native tile
#: (2x2 split of the 20x tiles, 256 px @ 0.5 MPP) -> ViT-S/16 -> LongNet CLS (baseline_external).
NATIVE_GRID_METHODS = {"gigapath_flash": "all", "tc_ssa": "slots32"}  # method -> its only knob
OWN_PIPELINE_METHODS["gigapath_flash"] = (("none",), ("longnet",))

#: Execution profiles applied uniformly to EVERY arm (tile encoder and slide encoder).
#: ``default`` = the precision the production caches were built with
#: (tile_cache_pipeline / cache_wsi_teacher: fp16 autocast, timm's own SDPA choice).
#: ``opt`` = optimized dense baseline: bf16 autocast, fused SDPA forced on every timm
#: Attention, SDPA restricted to flash/mem-efficient kernels, LoRA merged into the
#: weights (EAF arms only, a pure inference rewrite), optional torch.compile of the
#: tile encoder (static batch; last batch zero-padded).
PROFILES = {
    "default": {"amp_dtype": "float16", "force_fused_attn": False, "sdpa_fused_only": False,
                "merge_lora": False, "compile": False},
    "opt": {"amp_dtype": "bfloat16", "force_fused_attn": True, "sdpa_fused_only": True,
            "merge_lora": True, "compile": True},
}


@dataclass(frozen=True)
class ArmSpec:
    method: str
    knob: str  # "" for dense pipelines
    eaf: str
    readout: str
    profile: str = "default"

    @property
    def arm_id(self) -> str:
        if self.method == "full" and not self.knob:
            return f"full__{self.eaf}__{self.readout}"
        return "__".join(["bl", self.method, self.knob, self.eaf, self.readout])

    @property
    def key(self) -> str:
        return f"{self.arm_id}@{self.profile}"

    @property
    def budget(self) -> int | float | None:
        return parse_knob(self.knob)["budget"]

    @property
    def seed(self) -> int:
        return parse_knob(self.knob)["seed"]


def parse_knob(knob: str) -> dict:
    """``k25`` -> budget 25 (int); ``r0.10`` -> 0.10 (ratio); ``_s<seed>`` suffix -> seed. Else budget None."""
    budget: int | float | None = None
    seed = 0
    for part in str(knob or "").split("_"):
        if len(part) > 1 and part[0] == "s" and part[1:].isdigit():
            seed = int(part[1:])
        elif len(part) > 1 and part[0] == "k" and part[1:].isdigit():
            budget = int(part[1:])
        elif len(part) > 1 and part[0] == "r":
            try:
                budget = float(part[1:])
            except ValueError:
                pass
    return {"budget": budget, "seed": seed}


def grid_stride(knob: str) -> int | None:
    """Grid knob ``g<stride>`` (export_baseline_embeddings.knob convention) -> stride >= 1, else None."""
    p = str(knob or "").split("_")[0]
    return int(p[1:]) if len(p) > 1 and p[0] == "g" and p[1:].isdigit() and int(p[1:]) >= 1 else None


def strip_seed(knob: str) -> str:
    """Timing does not depend on the selection seed: ``r0.10_s3`` -> ``r0.10``."""
    return "_".join(p for p in str(knob or "").split("_") if not (len(p) > 1 and p[0] == "s" and p[1:].isdigit()))


def parse_arm(text: str, *, default_profile: str = "default") -> ArmSpec:
    """Parse an arm / representation id (legacy FF/EF/EE ids included)."""
    text = LEGACY_ARM_ALIASES.get(str(text).strip(), str(text).strip())
    name, _, profile = text.partition("@")
    name = LEGACY_ARM_ALIASES.get(name, name)
    profile = profile or default_profile
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r} in {text!r}; allowed {sorted(PROFILES)}")
    parts = name.split("__")
    if parts[0] == "bl":
        parts = parts[1:]
        if len(parts) != 4:
            raise ValueError(f"bad baseline id {text!r}; expected bl__<method>__<knob>__<eaf>__<readout>")
        method, knob, eaf, readout = parts
    elif parts[0] == "full" and len(parts) == 3:
        method, knob, eaf, readout = "full", "", parts[1], parts[2]
    else:
        raise ValueError(f"unknown arm id {text!r}")
    if eaf not in EAF_SETTINGS:
        raise ValueError(f"unknown eaf setting {eaf!r} in {text!r}; allowed {EAF_SETTINGS}")
    if readout not in READOUTS:
        raise ValueError(f"unknown readout {readout!r} in {text!r}; allowed {READOUTS}")
    if eaf == "tile_wsi" and readout != "titan":
        raise ValueError(f"{text!r}: eaf=tile_wsi is the pruned-TITAN readout; readout must be titan")
    eafs, readouts = OWN_PIPELINE_METHODS.get(method, (EAF_SETTINGS, ("titan", "meanpool")))
    if method in NATIVE_GRID_METHODS and knob != NATIVE_GRID_METHODS[method]:
        raise ValueError(f"{text!r}: {method} encodes every tile: knob must be {NATIVE_GRID_METHODS[method]!r}")
    if eaf not in eafs or readout not in readouts:
        raise ValueError(f"{text!r}: method {method!r} supports eaf {eafs} and readout {readouts}")
    if method in TOKEN_METHODS and not isinstance(parse_knob(knob)["budget"], float):
        raise ValueError(f"{text!r}: token baselines take a keep ratio knob r<ratio>[_s<seed>]")
    if method == "grid" and grid_stride(knob) is None and parse_knob(knob)["budget"] is None:
        raise ValueError(f"{text!r}: grid takes g<stride> (or k<int>/r<ratio>); knob {knob!r} has none")
    # EAGLE has exactly three settings (user decisions 2026-10-09 and 2026-10-19, docs/wsi_baselines.md "EAGLE: settings and rationale")
    if method == "eagle" and (eaf, readout) != EAGLE_SETTINGS[eagle_variant(method, knob)]:
        raise ValueError(f"{text!r}: eagle is k<k>_virchow2__none__meanpool (original), k<k>_virchow2eaf__tile__meanpool "
                         "(Virchow2 Tile-EAF) or k<k>__tile_wsi__titan (+EAF through CONCH)")
    return ArmSpec(method, knob, eaf, readout, profile)


#: Extra per-slide columns written by the wsi_baselines_v1 timing loop (on top of
#: PER_SLIDE_METRICS_FIELDS, which stay required and unchanged).
TIMING_EXTRA_FIELDS: tuple[str, ...] = (
    "arm", "method", "knob", "eaf", "readout", "profile", "mode", "status",
    "n_tiles_encoded", "n_tiles_selected", "selector_latency_seconds", "selector_read_seconds", "read_wait_seconds",
    "n_measured_runs",
)


# ---------------------------------------------------------------------------
# Measurement loop (torch imported lazily; callables injected so it is CPU-testable)
# ---------------------------------------------------------------------------


@dataclass
class ArmModels:
    """Everything one arm needs at run time.

    tile_encoder(images[B,3,H,W] on device) -> [B,768]; slide_encoder(feats[N,768] float, coords[N,2] long) -> [768];
    selector(coords, features=None) -> sorted indices (coords-only or feature selectors);
    prepass(slide_row) -> (sorted indices, seconds spent reading the WSI) (eagle / cluster_k, does its own reading)."""

    tile_encoder: object
    slide_encoder: object
    n_patches: int = 784
    kept_patches: int = 784
    wsi_keep_ratio: float = 1.0
    selector: object = None
    prepass: object = None
    batch_size: int = 64
    pad_to_batch: bool = False


def _sync(device) -> None:
    import torch

    if getattr(device, "type", str(device)).startswith("cuda"):
        torch.cuda.synchronize(device)


def encode_tiles(models: ArmModels, batches, *, device, amp_dtype) -> tuple:
    """Encode an iterable of uint8/float CPU image batches; returns (feats[N,768] float on device, read_wait_s)."""
    import torch

    feats, wait = [], 0.0
    it = iter(batches)
    use_amp = amp_dtype is not None
    while True:
        t = time.perf_counter()
        try:
            x = next(it)
        except StopIteration:
            break
        wait += time.perf_counter() - t
        if isinstance(x, (tuple, list)):
            x = x[0]
        n = int(x.shape[0])
        x = x.to(device, non_blocking=True)
        if models.pad_to_batch and n < models.batch_size:
            x = torch.cat([x, x.new_zeros((models.batch_size - n, *x.shape[1:]))])
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = models.tile_encoder(x)
        feats.append(out[:n].float())
    if not feats:
        raise RuntimeError("no tiles to encode")
    return torch.cat(feats), wait


def run_arm_once(arm: ArmSpec, models: ArmModels, *, coords, slide_row: dict, batches_for, device,
                 amp_dtype, patch_size_level0: int = 512, compute_only: bool = False) -> dict:
    """One end-to-end pass of ``arm`` on one slide.

    ``batches_for(indices)`` yields image batches for those tile indices (pre-read
    tensors in compute-only mode, a WSI-reading DataLoader in with-read mode).
    Stages are timed with device synchronization: selector pre-pass / selection,
    tile encoding of the tiles actually encoded, slide encoder / readout."""
    import numpy as np
    import torch

    n_total = int(len(coords))
    sync = (lambda: _sync(device))
    sel_s = sel_read = 0.0
    own: list = []
    with timed_section(sync) as total:
        idx = np.arange(n_total)
        if arm.method in PREPASS_SELECTORS:
            with timed_section(sync) as rec:
                idx, sel_read, *own = models.prepass(slide_row)  # own: batches of the pre-pass's own tiles
                idx = np.asarray(idx, dtype=np.int64)
            sel_s += rec["elapsed_seconds"]
        elif arm.method in COORD_SELECTORS:
            with timed_section(sync) as rec:
                idx = np.asarray(models.selector(coords, features=None), dtype=np.int64)
            sel_s += rec["elapsed_seconds"]
        elif arm.method != "full" and arm.method not in FEATURE_SELECTORS | set(OWN_PIPELINE_METHODS):
            raise NotImplementedError(f"timing for method {arm.method!r} is not wired")
        with timed_section(sync) as rec:
            feats, wait = encode_tiles(models, own[0] if own else batches_for(idx), device=device,
                                       amp_dtype=amp_dtype)
        tile_s = rec["elapsed_seconds"]
        n_encoded = len(idx)
        if arm.method in FEATURE_SELECTORS:
            with timed_section(sync) as rec:
                sub = np.asarray(models.selector(coords[idx], features=feats.cpu().numpy()), dtype=np.int64)
                feats, idx = feats[torch.as_tensor(sub, device=feats.device)], idx[sub]
            sel_s += rec["elapsed_seconds"]
        with timed_section(sync) as rec:
            if arm.readout == "meanpool":
                emb = feats.mean(0)
            else:
                xy = torch.as_tensor(np.asarray(coords)[idx][:, :2], dtype=torch.long, device=device)
                with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=amp_dtype,
                                                            enabled=amp_dtype is not None):
                    emb = models.slide_encoder(feats, xy)
        wsi_s = rec["elapsed_seconds"]
    if not bool(torch.isfinite(emb.float()).all()):
        raise RuntimeError(f"non-finite slide embedding for {arm.key} on {slide_row.get('slide_id')}")
    n_sel = len(idx)
    # compute-only: the pre-pass's own WSI read is excluded like every other read (kept in selector_read_seconds)
    drop = sel_read if compute_only else 0.0
    return {
        "selector_latency_seconds": sel_s - drop, "tile_latency_seconds": tile_s, "wsi_latency_seconds": wsi_s,
        "end_to_end_latency_seconds": total["elapsed_seconds"] - drop, "read_wait_seconds": wait,
        "selector_read_seconds": sel_read,
        "n_tiles": n_total, "n_tiles_encoded": n_encoded, "n_tiles_selected": n_sel,
        "tile_tokens_before": n_total * models.n_patches, "tile_tokens_after": n_encoded * models.kept_patches,
        "wsi_tokens_before": n_total,
        "wsi_tokens_after": max(1, int(round(n_sel * models.wsi_keep_ratio))) if n_sel else 0,
    }


def summarize_runs(runs: Sequence[dict], *, arm: ArmSpec, slide_id: str, mode: str,
                   peak_alloc_mb: float, peak_reserved_mb: float) -> dict:
    """Per-slide median over measured repeats -> one PER_SLIDE_METRICS row (+ TIMING_EXTRA_FIELDS)."""
    med = lambda k: median_and_dispersion([r[k] for r in runs])["median"]
    first = runs[0]
    tile_s, wsi_s = med("tile_latency_seconds"), med("wsi_latency_seconds")
    tr = retention_ratio(first["tile_tokens_before"], first["tile_tokens_after"])
    wr = retention_ratio(first["wsi_tokens_before"], first["wsi_tokens_after"]) if first["wsi_tokens_after"] else 0.0
    row = PerSlideMetrics(
        slide_id=slide_id, n_tiles=first["n_tiles"], representation=arm.key,
        tile_latency_seconds=tile_s, wsi_latency_seconds=wsi_s,
        end_to_end_latency_seconds=med("end_to_end_latency_seconds"),
        tile_throughput=first["n_tiles_encoded"] / max(tile_s, 1e-9),
        wsi_throughput=first["n_tiles_selected"] / max(wsi_s, 1e-9),
        peak_cuda_allocated_mb=peak_alloc_mb, peak_cuda_reserved_mb=peak_reserved_mb,
        tile_tokens_before=first["tile_tokens_before"], tile_tokens_after=first["tile_tokens_after"],
        wsi_tokens_before=first["wsi_tokens_before"], wsi_tokens_after=first["wsi_tokens_after"],
        tile_retention_ratio=tr, wsi_retention_ratio=wr, overall_token_retention=tr * wr,
    ).as_dict()
    row.update(arm=arm.arm_id, method=arm.method, knob=arm.knob, eaf=arm.eaf, readout=arm.readout,
               profile=arm.profile, mode=mode, status="ok", n_tiles_encoded=first["n_tiles_encoded"],
               n_tiles_selected=first["n_tiles_selected"],
               selector_latency_seconds=med("selector_latency_seconds"),
               selector_read_seconds=med("selector_read_seconds"),
               read_wait_seconds=med("read_wait_seconds"), n_measured_runs=len(runs))
    return row


# ---------------------------------------------------------------------------
# Real model construction (GPU path; only reached by the non-dry-run entrypoint)
# ---------------------------------------------------------------------------

def _apply_profile(module, profile: dict) -> dict:
    """Force fused SDPA on timm-style Attention modules (opt profile) and report the flags."""
    flags = [m for m in module.modules() if hasattr(m, "fused_attn")]
    if profile["force_fused_attn"]:
        for m in flags:
            m.fused_attn = True
    return {"n_attention_modules": len(flags),
            "fused_attn_values": sorted({bool(m.fused_attn) for m in flags})}


def _sdpa_wrap(fn, profile: dict):
    if not profile["sdpa_fused_only"]:
        return fn
    from torch.nn.attention import SDPBackend, sdpa_kernel

    backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]

    def wrapped(*a, **k):
        with sdpa_kernel(backends):
            return fn(*a, **k)

    return wrapped


class ModelBank:
    """Loads each frozen component once per profile and hands out per-arm ArmModels."""

    def __init__(self, *, eaf_wsi_root: Path, device, hf_token: str | None = None, batch_size: int = 64,
                 compile_tile_encoder: bool = True, patch_size_level0: int = 512):
        self.root, self.device, self.hf_token = Path(eaf_wsi_root), device, hf_token
        self.batch_size, self.compile_tile_encoder, self.psl0 = batch_size, compile_tile_encoder, patch_size_level0
        self._cache: dict = {}
        self.provenance: dict = {"components": {}, "checkpoints": {}}
        self.transform = None
        self.input_size = None

    def _profile(self, name: str) -> dict:
        p = dict(PROFILES[name])
        p["compile"] = p["compile"] and self.compile_tile_encoder
        return p

    def _ckpt(self, eaf: str) -> RepresentationArm:
        rep = resolve_representation_arm(EAF_TO_REPRESENTATION[eaf], eaf_wsi_root=self.root)
        for path, sha in ((rep.tile_eaf_checkpoint, rep.tile_eaf_checkpoint_sha256),
                          (rep.wsi_eaf_checkpoint, rep.wsi_eaf_checkpoint_sha256)):
            if path and path not in self.provenance["checkpoints"]:
                self.provenance["checkpoints"][path] = verify_checkpoint(Path(path), sha)
        return rep

    def _set_transform(self, transform, input_size, who: str) -> None:
        if self.transform is None:
            self.transform, self.input_size = transform, input_size
        elif repr(transform) != repr(self.transform) or input_size != self.input_size:
            raise RuntimeError(f"{who} preprocessing differs from the first tile encoder's; "
                               "pre-read tiles cannot be shared across arms")

    def tile_encoder(self, eaf: str, profile_name: str, method: str = "full"):
        enc = TILE_ENCODER_OF.get(method, method)
        kind = (enc if enc in EXTERNAL_TILE_ENCODERS or enc == EAGLE_VIRCHOW2_EAF
                else ("conch" if eaf == "none" else "tile_eaf"))
        key = ("tile", kind, profile_name)
        if key in self._cache:
            return self._cache[key]
        import torch

        profile = self._profile(profile_name)
        info: dict = {"profile": profile}
        if kind in EXTERNAL_TILE_ENCODERS:  # gated weights; own transform, never shares pre-read tiles
            from .baseline_external import REFERENCES, load_tile_encoder, tile_embed_fn

            try:
                ad = load_tile_encoder(kind, device=self.device, hf_token=self.hf_token)
            except Exception as exc:
                raise RuntimeError(f"{kind}: tile encoder weights could not be loaded (gated HF repo: request access "
                                   f"and set HF_TOKEN): "
                                   f"{type(exc).__name__}: {exc}") from exc
            self._cache[("transform", method)] = (ad.transform, ad.input_size)
            n_patches = kept = int(getattr(getattr(ad.model, "patch_embed", None), "num_patches", 0))
            info.update(_apply_profile(ad.model, profile), encoder=kind, reference=REFERENCES[kind])
            fn_module = tile_embed_fn(ad)
        elif eaf == "none":
            from .model_adapters import HookedViTTileTeacherAdapter

            ad = HookedViTTileTeacherAdapter.from_conch(token=self.hf_token, device=self.device)
            self._set_transform(ad.transform, ad.input_size, "conch_v15")
            module, n_patches, kept = ad.model, (ad.input_size // 16) ** 2, (ad.input_size // 16) ** 2
            info.update(_apply_profile(module, profile), encoder="conch_v15 (TITAN.return_conch)")
            fn_module = module
        else:
            from src.models.online_tile_eaf import pooled_embedding

            from .model_adapters import PrunedLoRATileTeacherAdapter

            if kind == EAGLE_VIRCHOW2_EAF:  # Virchow2 student on EAGLE's own 2-MPP tiles: own checkpoints, own transform
                v2 = resolve_virchow2_eaf(self.root)
                for path, sha in ((v2["tile_eaf_checkpoint"], v2["tile_eaf_checkpoint_sha256"]),
                                  (v2["forecaster_checkpoint"], v2["forecaster_checkpoint_sha256"])):
                    self.provenance["checkpoints"].setdefault(path, verify_checkpoint(Path(path), sha))
                ad = PrunedLoRATileTeacherAdapter(pruned_adapter_ckpt=v2["tile_eaf_checkpoint"],
                                                  forecaster_ckpt=v2["forecaster_checkpoint"], device=self.device)
                self._cache[("transform", method)] = (ad.transform, ad.input_size)
            else:
                rep = self._ckpt(eaf)
                ad = PrunedLoRATileTeacherAdapter(pruned_adapter_ckpt=rep.tile_eaf_checkpoint, device=self.device)
                self._set_transform(ad.transform, ad.input_size, "tile_eaf")
            pe = ad.pruned_encoder.eval()
            if profile["merge_lora"]:
                pe.backbone.merge_adapter()
            # Persistent pruning hook (same pruned forward as PrunedLoRAEncoder.forward) so the
            # compiled graph does not see a new closure on every call.
            self._cache[("hook", profile_name)] = hook = pe._pruning_hook()
            hook.__enter__()
            n_patches = ad.n_patches
            kept = max(1, int(round(n_patches * ad.keep_ratio)))
            info.update(_apply_profile(pe, profile), encoder=f"tile_eaf pruned+LoRA keep={ad.keep_ratio} "
                        f"prune_layer={ad.prune_layer}", lora_merged=profile["merge_lora"])
            backbone = pe.backbone
            fn_module = lambda x: pooled_embedding(backbone(x))  # noqa: E731
        if profile["compile"]:
            fn_module = torch.compile(fn_module, dynamic=False)
            info["torch_compile"] = {"mode": "default", "dynamic": False, "pad_last_batch": True}
        fn = _sdpa_wrap(fn_module, profile)
        self._cache[key] = out = (fn, n_patches, kept, profile)
        self.provenance["components"]["/".join(key)] = info
        return out

    def slide_encoder(self, eaf: str, readout: str, profile_name: str, psl0: int | None = None,
                      token_arm: ArmSpec | None = None):
        """``psl0``: TITAN tile footprint in level-0 px (default: the 20x grid's).
        ``token_arm``: a TOKEN_METHODS arm -> vanilla TITAN wrapped in its token pruning."""
        if readout == "meanpool":
            return (lambda f, xy: f.mean(0)), 1.0
        if readout == "longnet":  # GigaPath-Flash LongNet; xy = level-0 coords of the 2x2 sub-tiles
            key = ("slide", "longnet", profile_name)
            if key not in self._cache:
                from .baseline_external import attention_kernel, load_slide_encoder, slide_embed_fn

                try:
                    fn = slide_embed_fn(load_slide_encoder(device=self.device))
                except Exception as exc:
                    raise RuntimeError(f"gigapath_flash: slide encoder weights could not be loaded (gated HF repo: "
                                       f"accept the terms and set HF_TOKEN): {type(exc).__name__}: {exc}") from exc
                sub = self.psl0 // 2
                self._cache[key] = ((lambda f, xy: fn(f, xy, sub)), 1.0)
                self.provenance["components"]["/".join(key)] = {
                    "attention_kernel": attention_kernel(), "sub_tile_level0": sub, "torch_compile": False}
            return self._cache[key]
        if readout == "mil":  # TC-SSA forward -> class logits (the timed "slide encoder" stage)
            from .tc_ssa import timing_model

            if ("slide", "tc_ssa") not in self._cache:
                m = timing_model().to(self.device)
                self._cache[("slide", "tc_ssa")] = ((lambda f, xy: m(f.unsqueeze(0))[0][0]), 1.0)
                self.provenance["components"]["slide/tc_ssa"] = {"model": "TC-SSA random init, 32 slots, top-2, official size, input_dim 1024 (UNI)",
                                                                 "amp": "profile autocast"}
            return self._cache[("slide", "tc_ssa")]
        psl0 = psl0 or self.psl0
        kind = "pruned_titan" if eaf == "tile_wsi" else "titan"
        key = ("slide", kind, profile_name, str(psl0), eaf) + ((token_arm.arm_id,) if token_arm else ())
        if key in self._cache:
            return self._cache[key]
        profile = self._profile(profile_name)
        if kind == "titan":
            from .wsi_models.titan import TitanAdapter

            mkey = ("titan_model", profile_name)
            if mkey not in self._cache:
                self._cache[mkey] = TitanAdapter(token=self.hf_token).model.to(self.device).eval()
            model = self._cache[mkey]
            info = {**_apply_profile(model, profile), "patch_size_level0": psl0}
            fn, keep = (lambda f, xy: model.encode_slide_from_patch_features(f, xy, psl0)), 1.0
            if token_arm is not None:
                from src.models.wsi.token_baselines import TokenBaselineTitan, wsi_eaf_prune_geometry

                geo = wsi_eaf_prune_geometry(self.root)
                fn = TokenBaselineTitan(model, token_arm.method, layer=geo["layer"], keep_ratio=float(token_arm.budget),
                                        patch_size_level0=psl0, seed=token_arm.seed)
                keep, info["token_baseline"] = float(token_arm.budget), {"layer": geo["layer"], "source": geo}
        else:
            from src.evaluation.checkpoints import _load_pruned_titan

            rep = self._ckpt(eaf)
            student, meta = _load_pruned_titan(Path(rep.wsi_eaf_checkpoint), device=self.device, hf_token=self.hf_token)
            if profile["merge_lora"]:
                student.titan.merge_adapter()
            info = {**_apply_profile(student, profile), "student_meta": meta, "lora_merged": profile["merge_lora"]}
            fn, keep = student, float(student.keep_ratio)
        info["torch_compile"] = False  # variable bag size; slide encoder is not compiled
        self._cache[key] = out = (_sdpa_wrap(fn, profile), keep)
        self.provenance["components"]["/".join(key)] = info
        return out

    def arm_models(self, arm: ArmSpec) -> ArmModels:
        slide_fn, wsi_keep = self.slide_encoder(arm.eaf, arm.readout, arm.profile,
                                                token_arm=arm if arm.method in TOKEN_METHODS else None)
        variant = eagle_variant(arm.method, arm.knob)
        v2 = is_eagle_lowres(arm.method, arm.knob)  # re-encodes the pre-pass's own 2-MPP tiles (Virchow2 or its Tile-EAF)
        tile_fn, n_patches, kept, profile = self.tile_encoder(arm.eaf, arm.profile, variant if v2 else arm.method)
        selector = prepass = None
        if arm.method == "cluster_k":
            psl0 = self.psl0

            def prepass(row):  # Yottixel: open WSI -> mean RGB at 5x of every tile (timed read) -> mosaic k-means
                return cluster_k_prepass(row["raw_path"], row["coords"], psl0, budget=arm.budget, seed=arm.seed)
        elif arm.method in COORD_SELECTORS | FEATURE_SELECTORS:
            from .tile_selection import select_tiles  # A's module (lazy)

            psl0 = self.psl0

            def selector(coords, features=None):
                return select_tiles(arm.method, coords, features=features, budget=arm.budget, seed=arm.seed,
                                    patch_size_level0=psl0, stride=grid_stride(arm.knob) if arm.method == "grid" else None)
        elif arm.method in PREPASS_SELECTORS:
            # B's end-to-end in-memory pre-pass (low-res read -> CTransPath -> CHIEF scores -> top-k -> zoom-in).
            from .baseline_encoders import load_prepass_models, run_prepass

            key = ("prepass", arm.method)
            if key not in self._cache:
                self._cache[key] = load_prepass_models(arm.method, device=self.device, hf_token=self.hf_token)
                self.provenance["components"]["prepass/" + arm.method] = {
                    "source": "baseline_encoders.run_prepass", "amp": "float16 (B's pre-pass, all profiles)"}
            pm, psl0 = self._cache[key], self.psl0
            if not isinstance(arm.budget, int):
                raise ValueError(f"{arm.key}: pre-pass budget must be k<int>")

            def prepass(row):
                res = run_prepass(arm.method, row["raw_path"], k=arm.budget, models=pm,
                                  high_coords=None if v2 else row["coords"], high_size_l0=psl0)
                if not v2:
                    return res.selected_highres, float(res.timings.get("read", 0.0))
                # original EAGLE: Virchow2 on the selected low-res tiles already in memory (no zoom-in, no re-read)
                import torch

                tf, imgs, bs = self._cache[("transform", variant)][0], res.selected_images, self.batch_size
                batches = (torch.stack([tf(im) for im in imgs[i:i + bs]]) for i in range(0, len(imgs), bs))
                return res.selected_lowres, float(res.timings.get("read", 0.0)), batches
        return ArmModels(tile_encoder=tile_fn, slide_encoder=slide_fn, n_patches=n_patches, kept_patches=kept,
                         wsi_keep_ratio=wsi_keep, selector=selector, prepass=prepass, batch_size=self.batch_size,
                         pad_to_batch=profile["compile"])


#: method -> external tile encoder (baseline_external.load_tile_encoder) loaded instead of CONCH / Tile-EAF.
EXTERNAL_TILE_ENCODERS = ("virchow2", "gigapath_flash", "uni")
#: method -> its external tile encoder when the names differ (TC-SSA's official MIL features are UNI v1).
TILE_ENCODER_OF = {"tc_ssa": "uni"}


def cluster_k_prepass(wsi_path, coords, psl0: int, *, budget, seed: int) -> tuple:
    """Yottixel selector on one slide: (sorted tile indices, seconds spent opening + reading the WSI at 5x)."""
    import openslide

    from .baseline_encoders import yottixel_rgb_features
    from .tile_selection import select_tiles

    t = time.perf_counter()
    slide = openslide.OpenSlide(str(wsi_path))
    try:
        rgb = yottixel_rgb_features(slide, coords, psl0)
    finally:
        slide.close()
    read_s = time.perf_counter() - t
    return select_tiles("cluster_k", coords, features=rgb, budget=budget, seed=seed), read_s


def amp_dtype_for(profile_name: str):
    import torch

    return getattr(torch, PROFILES[profile_name]["amp_dtype"])
