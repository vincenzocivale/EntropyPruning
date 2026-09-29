"""TCGA compute/performance frontier: Full vs EAF keep20 / keep15 / keep10.

Library behind ``scripts/evaluation/tcga_compute_frontier.py``.

Hard rules enforced here (and recorded in the output provenance):

* Configurations are PRE-SELECTED on HISTAI (lowest ``histai_val_loss`` in
  ``configs/registry/checkpoints.toml``, per family and keep ratio). TCGA
  results are never used to choose a source layer / hyperparameters:
  ``selection_source`` is always ``histai_val_loss_only``.
* A config whose keep ratio is absent from the frozen registry is REFUSED
  (:class:`FrozenRegistryError`), as is any input carrying a different
  ``selection_source``.
* A config without a checkpoint on disk is reported ``missing_checkpoint``;
  no delta, throughput or runtime is ever fabricated (null + reason).
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Sequence

try:  # py>=3.11
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore


SELECTION_SOURCE = "histai_val_loss_only"
FULL_CONFIG = "full"
EAF_ALIASES = {"eaf_final": "eaf_keep15"}
FULL_ALIASES = {"full", "full_tile__full_wsi", "ff"}
DELTA_COLUMNS = (
    "task_id", "family", "representation_a", "representation_b", "metric",
    "delta", "ci_low", "ci_high", "n_slides", "n_patients",
)
FRONTIER_COLUMNS = (
    "config", "keep_ratio", "compute_retained", "speedup", "throughput", "runtime",
    "family", "metric", "delta", "ci_low", "ci_high", "status",
    "task_id", "n_slides", "n_patients", "throughput_null_reason",
    "runtime_null_reason", "compute_retained_null_reason", "tile_keep", "wsi_keep",
)
DEFAULT_KEEPS = (0.20, 0.15, 0.10)

STATUS_OK = "ok"
STATUS_REFERENCE = "reference"
STATUS_MISSING_CKPT = "missing_checkpoint"
STATUS_MISSING_CACHE = "missing_tcga_cache"
STATUS_NO_DELTA = "no_paired_delta"


class FrozenRegistryError(ValueError):
    """Config / selection source not allowed by the frozen registry."""


def config_name(keep_ratio: float) -> str:
    return f"eaf_keep{int(round(keep_ratio * 100)):02d}"


def canonical_config(name: str) -> str:
    name = str(name).strip()
    if name in FULL_ALIASES:
        return FULL_CONFIG
    return EAF_ALIASES.get(name, name)


# ---------------------------------------------------------------------------
# Frozen registry
# ---------------------------------------------------------------------------


@dataclass
class FrozenRegistry:
    tile: list[dict] = field(default_factory=list)
    wsi: list[dict] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> "FrozenRegistry":
        with Path(path).open("rb") as fh:
            data = tomllib.load(fh).get("checkpoints", {})
        keep = lambda rows: [r for r in rows if r.get("checkpoint_kind") == "best"]
        return cls(tile=keep(data.get("tile_eaf", [])), wsi=keep(data.get("wsi_eaf", [])))

    def keep_ratios(self) -> set[float]:
        return {round(float(r["keep_ratio"]), 4) for r in self.tile + self.wsi}

    def config_names(self) -> list[str]:
        return [config_name(k) for k in sorted(self.keep_ratios(), reverse=True)]

    def select(self, family: str, keep_ratio: float) -> dict | None:
        """PRIMARY_FROZEN entry if any, else lowest HISTAI val loss (never TCGA)."""
        rows = [
            r for r in (self.tile if family == "tile" else self.wsi)
            if abs(float(r["keep_ratio"]) - keep_ratio) < 1e-9
            and r.get("validation_metric") == "histai_val_loss"
            and r.get("validation_value") is not None
        ]
        frozen = [r for r in rows if r.get("classification") == "PRIMARY_FROZEN"]
        if frozen:  # HISTAI-frozen primary (eaf_final) takes precedence
            rows = frozen
        return min(rows, key=lambda r: r["validation_value"]) if rows else None


def keep_from_config(config: str, registry: FrozenRegistry) -> float:
    config = canonical_config(config)
    if config == FULL_CONFIG:
        return 1.0
    for k in registry.keep_ratios():
        if config_name(k) == config:
            return k
    raise FrozenRegistryError(
        f"config {config!r} is not in the frozen registry "
        f"(allowed: {registry.config_names()}); TCGA may not introduce configs"
    )


def assert_selection_source(value: str | None) -> None:
    if value is not None and value != SELECTION_SOURCE:
        raise FrozenRegistryError(
            f"selection_source={value!r} refused; only {SELECTION_SOURCE!r} is allowed "
            "(TCGA must never select source layer/hyperparameters)"
        )


# ---------------------------------------------------------------------------
# Disk inspection
# ---------------------------------------------------------------------------


def _ckpt_status(entry: dict | None, root: Path) -> dict:
    if entry is None:
        return {"variant_id": None, "path": None, "exists": False,
                "reason": "no checkpoint for this keep ratio in frozen registry"}
    path = root / entry["path"]
    return {"variant_id": entry["variant_id"], "path": str(path), "exists": path.is_file(),
            "histai_val_loss": entry.get("validation_value"),
            "source_layer": entry.get("source_layer"),
            "reason": None if path.is_file() else "checkpoint file not found on disk"}


def _tcga_cache_status(tile_entry: dict | None, root: Path) -> dict:
    if tile_entry is None:
        return {"path": None, "exists": False, "reason": "no tile variant selected"}
    p = root / "caches/tile_eaf/tcga_v1" / f"conch_v15__pruned_{tile_entry['variant_id']}"
    ok = p.is_dir() and any(p.iterdir())
    return {"path": str(p), "exists": ok, "reason": None if ok else "TCGA pruned tile cache absent"}


def inspect_config(config: str, registry: FrozenRegistry, root: Path) -> dict:
    keep = keep_from_config(config, registry)
    if canonical_config(config) == FULL_CONFIG:
        return {"config": FULL_CONFIG, "keep_ratio": 1.0, "wsi_checkpoint": None,
                "tile_checkpoint": None, "tcga_tile_cache": None, "status": STATUS_REFERENCE}
    wsi_e, tile_e = registry.select("wsi", keep), registry.select("tile", keep)
    wsi = _ckpt_status(wsi_e, root)
    tile = _ckpt_status(tile_e, root)
    cache = _tcga_cache_status(tile_e, root)
    if not wsi["exists"] or not tile["exists"]:
        status = STATUS_MISSING_CKPT
    elif not cache["exists"]:
        status = STATUS_MISSING_CACHE
    else:
        status = STATUS_OK
    return {"config": config_name(keep), "keep_ratio": keep, "wsi_checkpoint": wsi,
            "tile_checkpoint": tile, "tcga_tile_cache": cache, "status": status}


# ---------------------------------------------------------------------------
# Compute retained / measurements
# ---------------------------------------------------------------------------


def nominal_keep_knobs(keep_ratio: float) -> tuple[float, float]:
    """(tile_keep, wsi_keep): NOMINAL keep-ratio hyperparameters of each stage.

    They act on different axes (tile stage: patch tokens inside every tile
    encoder forward; WSI stage: tiles of the bag inside TITAN) and prune only
    after their prune layer, so they must NOT be multiplied into a "compute
    retained" figure. Compute retained is reported only from measured FLOPs.
    """
    return keep_ratio, keep_ratio


def load_measurements(path: Path | None) -> dict[str, dict]:
    """Aggregate ``per_slide_metrics.csv`` of the efficiency benchmark.

    Returns {config: {runtime, throughput, n_slides}}. runtime = median
    end_to_end_latency_seconds; throughput = 1/runtime (slides/s).
    ``eaf_final`` maps to ``eaf_keep15`` (the only EAF arm the benchmark runs).
    """
    if path is None or not Path(path).is_file():
        return {}
    by: dict[str, list[float]] = {}
    fl: dict[str, list[float]] = {}
    with Path(path).open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            tf, wf = _num(row.get("estimated_tile_flops")), _num(row.get("estimated_wsi_flops"))
            if tf is not None and wf is not None:
                fl.setdefault(canonical_config(row.get("representation", "")), []).append(tf + wf)
            try:
                v = float(row["end_to_end_latency_seconds"])
            except (KeyError, ValueError, TypeError):
                continue
            if math.isfinite(v) and v > 0:
                by.setdefault(canonical_config(row.get("representation", "")), []).append(v)
    flops = {c: median(v) for c, v in fl.items()}
    out = {c: {"runtime": median(v), "throughput": 1.0 / median(v), "n_slides": len(v),
               "flops": flops.get(c)} for c, v in by.items()}
    full = out.get(FULL_CONFIG)
    for c, m in out.items():
        m["speedup"] = full["runtime"] / m["runtime"] if full else None
        f_full = full.get("flops") if full else None
        m["compute_retained"] = m["flops"] / f_full if (m["flops"] and f_full) else None
    return out


# ---------------------------------------------------------------------------
# Paired deltas
# ---------------------------------------------------------------------------


def read_deltas(path: Path | None, *, force_family: str | None = None) -> list[dict]:
    if path is None:
        return []
    with Path(path).open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in DELTA_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing required columns {missing}")
        rows = list(reader)
    for r in rows:
        assert_selection_source(r.get("selection_source") or None)
        if force_family:
            r["family"] = force_family
    return rows


def _num(x: Any) -> float | None:
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def build_frontier(
    *, registry: FrozenRegistry, root: Path, deltas: Sequence[dict],
    measurements: dict[str, dict], configs: Sequence[str] | None = None,
) -> tuple[list[dict], dict]:
    names = [canonical_config(c) for c in (configs or registry.config_names())]
    for c in names:
        keep_from_config(c, registry)  # refuses configs outside frozen registry
    by_cfg: dict[str, list[dict]] = {}
    for r in deltas:
        if canonical_config(r["representation_a"]) != FULL_CONFIG:
            raise FrozenRegistryError(
                f"representation_a={r['representation_a']!r}; reference must be full")
        cfg = canonical_config(r["representation_b"])
        keep_from_config(cfg, registry)  # refuse unknown / TCGA-introduced configs
        by_cfg.setdefault(cfg, []).append(r)

    inspected = {c: inspect_config(c, registry, root) for c in [FULL_CONFIG, *names]}
    rows: list[dict] = []
    for cfg, info in inspected.items():
        keep = info["keep_ratio"]
        tr, wr = nominal_keep_knobs(keep)
        m = measurements.get(cfg)
        cr = m.get("compute_retained") if m else None
        base = {
            "config": info["config"], "keep_ratio": keep, "compute_retained": cr,
            "speedup": m.get("speedup") if m else None,
            "compute_retained_null_reason": None if cr is not None else "no measured FLOPs (estimated_tile_flops/estimated_wsi_flops) for this config or Full; not derived from keep ratios",
            "tile_keep": tr, "wsi_keep": wr,
            "throughput": m["throughput"] if m else None,
            "runtime": m["runtime"] if m else None,
            "throughput_null_reason": None if m else "no efficiency measurement for this config",
            "runtime_null_reason": None if m else "no efficiency measurement for this config",
        }
        if cfg == FULL_CONFIG:
            rows.append({**base, "family": None, "metric": None, "delta": 0.0, "ci_low": None,
                         "ci_high": None, "status": STATUS_REFERENCE, "task_id": None,
                         "n_slides": None, "n_patients": None})
            continue
        drows = by_cfg.get(cfg, [])
        if info["status"] == STATUS_MISSING_CKPT or not drows:
            status = info["status"] if info["status"] != STATUS_OK else STATUS_NO_DELTA
            # never report deltas for a config whose checkpoint is absent
            rows.append({**base, "family": None, "metric": None, "delta": None, "ci_low": None,
                         "ci_high": None, "status": status, "task_id": None,
                         "n_slides": None, "n_patients": None})
            continue
        for r in drows:
            rows.append({**base, "family": r["family"], "metric": r["metric"],
                         "delta": _num(r["delta"]), "ci_low": _num(r["ci_low"]),
                         "ci_high": _num(r["ci_high"]), "status": info["status"],
                         "task_id": r["task_id"], "n_slides": r["n_slides"],
                         "n_patients": r["n_patients"]})
    return rows, inspected


def write_frontier_csv(rows: Iterable[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FRONTIER_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in FRONTIER_COLUMNS})


def write_frontier_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")


def plot_frontier(rows: Sequence[dict], out_prefix: Path) -> list[Path]:
    """PNG+PDF: compute retained / throughput / runtime vs delta (only rows with data)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = [r for r in rows if r["delta"] is not None and r["status"] == STATUS_OK]
    xs = [("speedup", "Measured speedup vs Full"), ("compute_retained", "Compute retained (measured FLOPs)"), ("throughput", "Throughput (slides/s)"),
          ("runtime", "Runtime (s/slide)")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), constrained_layout=True)
    for ax, (key, label) in zip(axes, xs):
        for fam in sorted({r["family"] for r in pts}):
            sub = [r for r in pts if r["family"] == fam and r[key] is not None]
            if not sub:
                continue
            ax.errorbar([r[key] for r in sub], [r["delta"] for r in sub],
                        yerr=[[r["delta"] - r["ci_low"] if r["ci_low"] is not None else 0 for r in sub],
                              [r["ci_high"] - r["delta"] if r["ci_high"] is not None else 0 for r in sub]],
                        fmt="o", capsize=3, label=fam)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xlabel(label)
        ax.set_ylabel("Δ (EAF − Full)")
        if not ax.lines and not ax.collections:
            ax.text(0.5, 0.5, "no data", ha="center", transform=ax.transAxes)
        else:
            ax.legend(fontsize=7)
    outs = []
    for ext in ("png", "pdf"):
        p = out_prefix.with_suffix(f".{ext}")
        fig.savefig(p, dpi=200)
        outs.append(p)
    plt.close(fig)
    return outs
