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


# ---------------------------------------------------------------------------
# wsi_baselines_v1: accuracy-vs-time frontier over every representation
# (bl__*, full / EF / EE) and every WSI benchmark. Unlike the keep-ratio
# frontier above, configs are not restricted to the frozen EAF registry:
# any representation an evaluator has scored and that parses as an arm id
# (efficiency.parse_arm) is a frontier point.
# ---------------------------------------------------------------------------

BASELINE_EVAL_FAMILIES = ("tcga_classification", "tcga_survival", "tcga_cptac_external",
                          "pathobench_panel", "pathobench_extension")
#: Per task, the first available of these (primary tier) is the frontier metric.
PRIMARY_METRICS = ("auroc", "macro_auroc_ovr", "uno_c")
TASK_KEY_COLUMNS = ("task_id", "dataset", "task", "cohort", "endpoint", "classifier", "test_cohort")
VALUE_COLUMNS = ("mean_over_seeds", "mean_over_folds", "value_pooled")
TIME_COLUMNS = ("s_compute_default", "s_read_default", "s_compute_opt", "s_read_opt")
BASELINE_FRONTIER_COLUMNS = (
    "benchmark", "representation", "method", "knob", "budget", "eaf", "readout",
    *TIME_COLUMNS, "x_seconds", "x_column",
    "speedup_vs_full", "speedup_vs_full_opt", "speedup_vs_full_opt_basis",
    "metric", "n_tasks", "metric_mean", "ci_low", "ci_high",
    "delta_vs_full", "delta_ci_low", "delta_ci_high", "n_tasks_paired",
    "eval_run", "timing_runs", "timing_is_smoke", "timing_null_reason", "pareto",
)


def discover_eval_runs(eval_root: Path, families: Sequence[str] = BASELINE_EVAL_FAMILIES) -> list[tuple[str, Path]]:
    """(benchmark, run_dir) for every COMPLETE evaluator run (RUN_COMPLETE.json + task_results.csv).

    benchmark = the path between the family dir and the run dir, e.g. ``tcga_wsi_v1`` or
    ``pathobench_extension_v1/valentino_surv``."""
    out = []
    for fam in families:
        base = Path(eval_root) / fam
        if not base.is_dir():
            continue
        for tr in sorted(base.rglob("task_results.csv")):
            run = tr.parent
            if (run / "RUN_COMPLETE.json").is_file():
                out.append(("/".join(run.parent.relative_to(base).parts), run))
    return out


def load_task_metrics(run_dir: Path) -> list[dict]:
    """Primary-metric value per (representation, task) from one run's task_results.csv."""
    with (Path(run_dir) / "task_results.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    picked: dict[tuple, dict] = {}
    for r in rows:
        if r.get("metric") not in PRIMARY_METRICS:
            continue
        if any(r.get(c) not in (None, "", "primary") for c in ("metric_tier", "endpoint_tier", "eligibility")):
            continue
        value = next((_num(r.get(c)) for c in VALUE_COLUMNS if _num(r.get(c)) is not None), None)
        if value is None:
            continue
        task = "|".join(f"{c}={r[c]}" for c in TASK_KEY_COLUMNS if r.get(c) not in (None, ""))
        key = (r["representation"], task)
        rank = PRIMARY_METRICS.index(r["metric"])
        if key not in picked or rank < picked[key]["rank"]:
            picked[key] = {"representation": r["representation"], "task": task, "metric": r["metric"],
                           "value": value, "rank": rank}
    return list(picked.values())


def _boot_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 0) -> tuple[float | None, float | None]:
    """95% percentile bootstrap CI of the mean, resampling TASKS."""
    import numpy as np

    v = np.asarray([x for x in values if x is not None], dtype=float)
    if len(v) < 2:
        return None, None
    means = np.random.default_rng(seed).choice(v, size=(n_boot, len(v)), replace=True).mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _leaf_paths(x: Any) -> list[str]:
    if isinstance(x, dict):
        return [p for v in x.values() for p in _leaf_paths(v)]
    if isinstance(x, (list, tuple)):
        return [p for v in x for p in _leaf_paths(v)]
    return [str(x)] if x not in (None, "") else []


def override_representations(run_dir: Path) -> dict[str, str | None]:
    """{evaluator label: real representation id} for labels whose cache was overridden with a baseline dir.

    Baseline runs reuse an evaluator's EAF slot (``--cache-override-eaf`` / ``-b`` / ``--eaf-subdir``), so
    task_results.csv says ``eaf_keep15`` while ``run_provenance.json`` ``cache_roots[label]`` points at
    ``caches/wsi_eaf/<key>/bl__.../[cohort]``. The ``bl__*`` path component is the representation. A label
    whose leaves disagree (several bl__ dirs, or bl__ mixed with a non-baseline dir) maps to None (unusable)."""
    prov = Path(run_dir) / "run_provenance.json"
    if not prov.is_file():
        return {}
    roots = json.loads(prov.read_text()).get("cache_roots") or {}
    out: dict[str, str | None] = {}
    for label, val in roots.items() if isinstance(roots, dict) else ():
        leaves = _leaf_paths(val)
        reps = [next((c for c in Path(p).parts if c.startswith("bl__")), None) for p in leaves]
        if any(reps):
            out[label] = reps[0] if len(set(reps)) == 1 else None
    return out


def collect_baseline_accuracy(runs: Sequence[tuple[str, Path]], *, per_task: bool = False) -> list[dict]:
    """Per (benchmark, canonical arm id): metrics from the LATEST complete run that scored it.
    ``per_task=True``: one row per task instead, with benchmark ``<benchmark>::<task>``.

    Labels whose cache was overridden with a ``bl__*`` dir (see :func:`override_representations`) are
    attributed to that baseline, never to the label's own representation (e.g. ``eaf_keep15``).
    Runs without overrides are applied last, so they win for the representations they score (full / EF /
    EE). Delta vs full is paired per task against ``full`` from the SAME run (the evaluator scores both
    on the slides both caches cover); only when that run has no ``full`` is the benchmark's full row used."""
    from .efficiency import parse_arm

    latest: dict[tuple[str, str], tuple[Path, list[dict]]] = {}
    same_run_full: dict[tuple[str, str], float] = {}
    relabels = {run: override_representations(run) for _, run in runs}
    # run dirs start with a UTC timestamp; override (baseline) runs first so canonical runs win
    for bench, run in sorted(runs, key=lambda x: (not relabels[x[1]], x[1].name)):
        relabel = relabels[run]
        by_rep: dict[str, list[dict]] = {}
        for m in load_task_metrics(run):
            rep = relabel.get(m["representation"], m["representation"])
            if rep is None:
                continue  # ambiguous override: not attributable to one representation
            by_rep.setdefault(rep, []).append({**m, "representation": rep})
        for rep, ms in by_rep.items():
            try:
                arm = parse_arm(rep)
            except ValueError:
                continue  # not a frontier representation (e.g. hest 'eaf')
            if arm.arm_id == "full__none__titan":
                same_run_full.update({(str(run), m["task"]): m["value"] for m in ms})
            if per_task:
                for m in ms:
                    latest[(f"{bench}::{m['task']}", arm.arm_id)] = (run, [m])
            else:
                latest[(bench, arm.arm_id)] = (run, ms)
    out = []
    for (bench, arm_id), (run, ms) in sorted(latest.items()):
        full = latest.get((bench, "full__none__titan"))
        full_by_task = {m["task"]: m["value"] for m in (full[1] if full else [])}
        if any((str(run), m["task"]) in same_run_full for m in ms):
            full_by_task = {m["task"]: same_run_full[(str(run), m["task"])] for m in ms
                            if (str(run), m["task"]) in same_run_full}
        vals = [m["value"] for m in ms]
        deltas = [m["value"] - full_by_task[m["task"]] for m in ms if m["task"] in full_by_task]
        lo, hi = _boot_ci(vals)
        dlo, dhi = _boot_ci(deltas)
        out.append({"benchmark": bench, "representation": arm_id,
                    "metric": "/".join(sorted({m["metric"] for m in ms})), "n_tasks": len(ms),
                    "metric_mean": sum(vals) / len(vals), "ci_low": lo, "ci_high": hi,
                    "delta_vs_full": sum(deltas) / len(deltas) if deltas else None,
                    "delta_ci_low": dlo, "delta_ci_high": dhi, "n_tasks_paired": len(deltas),
                    "eval_run": str(run)})
    return out


def load_baseline_timing(paths: Sequence[Path]) -> dict[tuple[str, str, str], dict]:
    """{(arm id with seed stripped, profile, mode): {seconds, n_slides, runs, smoke}} from timing
    per_slide_metrics.csv files (median over slides of the per-slide medians, status ok only).
    Later files override earlier ones for the same key."""
    from .efficiency import parse_arm, strip_seed

    per: dict[tuple[str, str, str], dict] = {}
    for path in paths:
        path = Path(path)
        smoke = False
        prov = path.parent / "provenance.json"
        if prov.is_file():
            smoke = bool(json.loads(prov.read_text()).get("smoke"))
        vals: dict[tuple, list[float]] = {}
        with path.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("status", "ok") != "ok":
                    continue
                v = _num(r.get("end_to_end_latency_seconds"))
                if v is None:
                    continue
                arm = parse_arm(r.get("arm") or r["representation"], default_profile=r.get("profile") or "default")
                aid = arm.arm_id if arm.method == "full" else "__".join(
                    ["bl", arm.method, strip_seed(arm.knob), arm.eaf, arm.readout])
                vals.setdefault((aid, arm.profile, r.get("mode") or "compute"), []).append(v)
        for k, v in vals.items():
            per[k] = {"seconds": median(v), "n_slides": len(v), "runs": str(path.parent), "smoke": smoke}
    return per


def _timing_key(arm_id: str) -> str:
    from .efficiency import parse_arm, strip_seed

    a = parse_arm(arm_id)
    return a.arm_id if a.method == "full" else "__".join(["bl", a.method, strip_seed(a.knob), a.eaf, a.readout])


def build_baseline_frontier(accuracy: Sequence[dict], timing: dict, *, x_column: str = "s_compute_opt") -> list[dict]:
    from .efficiency import parse_arm

    def t(aid, profile, mode):
        m = timing.get((_timing_key(aid), profile, mode))
        return m["seconds"] if m else None

    full = {(p, m): t("full__none__titan", p, m) for p in ("default", "opt") for m in ("compute", "read")}
    rows = []
    for acc in accuracy:
        arm = parse_arm(acc["representation"])
        times = {f"s_{m}_{p}": t(arm.arm_id, p, m) for p in ("default", "opt") for m in ("compute", "read")}
        x_col = x_column if times.get(x_column) is not None else "s_compute_default"
        x = times.get(x_col)
        sp = (full[("default", "compute")] / times["s_compute_default"]
              if full[("default", "compute")] and times["s_compute_default"] else None)
        basis = "opt_vs_opt" if times["s_compute_opt"] else ("default_arm_vs_full_opt" if times["s_compute_default"] else None)
        arm_t = times["s_compute_opt"] or times["s_compute_default"]
        sp_opt = full[("opt", "compute")] / arm_t if full[("opt", "compute")] and arm_t else None
        runs = sorted({timing[k]["runs"] for k in timing if k[0] == _timing_key(arm.arm_id)})
        smoke = any(timing[k]["smoke"] for k in timing if k[0] == _timing_key(arm.arm_id))
        rows.append({**acc, "method": arm.method, "knob": arm.knob, "budget": arm.budget, "eaf": arm.eaf,
                     "readout": arm.readout, **times, "x_seconds": x, "x_column": x_col if x else None,
                     "speedup_vs_full": sp, "speedup_vs_full_opt": sp_opt,
                     "speedup_vs_full_opt_basis": basis if sp_opt else None,
                     "timing_runs": ";".join(runs), "timing_is_smoke": smoke if runs else None,
                     "timing_null_reason": None if x else "no timing measurement for this arm", "pareto": False})
    for bench in {r["benchmark"] for r in rows}:
        pts = [r for r in rows if r["benchmark"] == bench and r["x_seconds"] is not None]
        for r in pts:  # non-dominated: no other point at least as fast AND at least as accurate (one strictly)
            r["pareto"] = not any(
                o is not r and o["x_seconds"] <= r["x_seconds"] and o["metric_mean"] >= r["metric_mean"]
                and (o["x_seconds"] < r["x_seconds"] or o["metric_mean"] > r["metric_mean"]) for o in pts)
    return sorted(rows, key=lambda r: (r["benchmark"], r["x_seconds"] is None, r["x_seconds"] or 0))


def write_rows_csv(rows: Iterable[dict], path: Path, columns: Sequence[str] = BASELINE_FRONTIER_COLUMNS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(columns), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in columns})


def plot_baseline_frontier(rows: Sequence[dict], bench: str, path: Path) -> Path | None:
    """One curve per method x eaf setting x readout: same colour per method, original dashed, +EAF solid."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = [r for r in rows if r["benchmark"] == bench and r["x_seconds"] is not None]
    if not pts:
        return None
    methods = sorted({r["method"] for r in pts})
    cmap = plt.get_cmap("tab10")
    colour = {m: cmap(i % 10) for i, m in enumerate(methods)}
    style = {"none": "--", "tile": "-.", "tile_wsi": "-"}
    marker = {"titan": "o", "meanpool": "s", "mil": "^"}
    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    for key in sorted({(r["method"], r["eaf"], r["readout"]) for r in pts}):
        sub = sorted((r for r in pts if (r["method"], r["eaf"], r["readout"]) == key), key=lambda r: r["x_seconds"])
        m, e, ro = key
        yerr = [[r["metric_mean"] - r["ci_low"] if r["ci_low"] is not None else 0 for r in sub],
                [r["ci_high"] - r["metric_mean"] if r["ci_high"] is not None else 0 for r in sub]]
        ax.errorbar([r["x_seconds"] for r in sub], [r["metric_mean"] for r in sub], yerr=yerr, color=colour[m],
                    ls=style[e], marker=marker[ro], ms=5, capsize=2, lw=1.4,
                    mfc=colour[m] if e != "none" else "white", label=f"{m} | eaf={e} | {ro}")
    par = sorted((r for r in pts if r["pareto"]), key=lambda r: r["x_seconds"])
    ax.plot([r["x_seconds"] for r in par], [r["metric_mean"] for r in par], color="black", lw=0.8, alpha=0.5,
            drawstyle="steps-post", label="Pareto front")
    ax.set_xscale("log")
    xc = sorted({r["x_column"] for r in pts})
    ax.set_xlabel(f"median s/slide ({', '.join(xc)}; log)")
    ax.set_ylabel(f"mean {'/'.join(sorted({r['metric'] for r in pts}))} over tasks (95% task-bootstrap CI)")
    smoke = " [SMOKE timing]" if any(r.get("timing_is_smoke") for r in pts) else ""
    ax.set_title(f"{bench}{smoke}")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="best")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path
