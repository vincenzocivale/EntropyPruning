#!/usr/bin/env python
"""TCGA compute/performance frontier: Full vs EAF keep20 / keep15 / keep10.

Configs are pre-selected on HISTAI (checkpoints.toml, lowest histai_val_loss);
TCGA never selects layers/hyperparameters. Configs outside the frozen registry
are refused; configs with no checkpoint on disk are `missing_checkpoint`.
Dry-run (--dry-run) inspects disk and writes outputs with null deltas/measurements.

    python scripts/evaluation/tcga_compute_frontier.py --out-dir OUT \
        [--paired-deltas classification/paired_deltas.csv] \
        [--survival-paired-deltas survival/paired_deltas.csv] \
        [--family-summary family_summary.csv] \
        [--measurements $EAF_WSI_ROOT/results/efficiency/wsi_efficiency_v1/per_slide_metrics.csv] \
        [--plot] [--dry-run]
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline import tcga_frontier as tf  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eaf-wsi-root", type=Path, default=Path(os.environ.get("EAF_WSI_ROOT", "")))
    p.add_argument("--registry", type=Path, default=REPO_ROOT / "configs/registry/checkpoints.toml")
    p.add_argument("--paired-deltas", type=Path)
    p.add_argument("--survival-paired-deltas", type=Path)
    p.add_argument("--family-summary", type=Path)
    p.add_argument("--measurements", type=Path,
                   help="wsi_efficiency_v1 per_slide_metrics.csv (default: results/efficiency/wsi_efficiency_v1/ if present)")
    p.add_argument("--configs", nargs="+", help="subset of frozen configs, e.g. eaf_keep20 eaf_keep15")
    p.add_argument("--selection-source", default=tf.SELECTION_SOURCE)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--plot", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="ignore delta inputs; inspect disk only")
    a = p.parse_args(argv)
    if not str(a.eaf_wsi_root):
        p.error("--eaf-wsi-root or $EAF_WSI_ROOT must be set")
    try:
        tf.assert_selection_source(a.selection_source)
        registry = tf.FrozenRegistry.load(a.registry)
        deltas = []
        if not a.dry_run:
            deltas = tf.read_deltas(a.paired_deltas) + tf.read_deltas(
                a.survival_paired_deltas, force_family="survival")
        meas_path = a.measurements or a.eaf_wsi_root / "results/efficiency/wsi_efficiency_v1/per_slide_metrics.csv"
        measurements = {} if a.dry_run else tf.load_measurements(meas_path)
        rows, inspected = tf.build_frontier(registry=registry, root=a.eaf_wsi_root, deltas=deltas,
                                            measurements=measurements, configs=a.configs)
    except tf.FrozenRegistryError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    fam_summary = []
    if a.family_summary and a.family_summary.is_file() and not a.dry_run:
        with a.family_summary.open(newline="", encoding="utf-8") as fh:
            fam_summary = list(csv.DictReader(fh))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    tf.write_frontier_csv(rows, a.out_dir / "frontier.csv")
    plots = tf.plot_frontier(rows, a.out_dir / "frontier") if a.plot else []
    tf.write_frontier_json(a.out_dir / "frontier.json", {
        "selection_source": tf.SELECTION_SOURCE,
        "tcga_used_for_selection": False,
        "selection_rule": "per family and keep ratio: PRIMARY_FROZEN entry in checkpoints.toml if present, else lowest histai_val_loss (best.pt)",
        "frozen_registry": str(a.registry), "frozen_configs": registry.config_names(),
        "dry_run": a.dry_run, "inputs": {
            "paired_deltas": str(a.paired_deltas) if a.paired_deltas else None,
            "survival_paired_deltas": str(a.survival_paired_deltas) if a.survival_paired_deltas else None,
            "measurements": str(meas_path) if measurements else None},
        "compute_retained_definition": "measured only: sum(estimated_tile_flops+estimated_wsi_flops) ratio to Full; null if not measured. tile_keep/wsi_keep are nominal knobs on different axes and are NOT multiplied",
        "throughput_runtime_definition": "median end_to_end_latency_seconds from wsi_efficiency_v1 per_slide_metrics.csv; throughput=1/runtime; null when not measured",
        "configs": inspected, "family_summary": fam_summary, "n_rows": len(rows),
        "plots": [str(x) for x in plots]})
    print(f"wrote {a.out_dir/'frontier.csv'} ({len(rows)} rows); statuses: "
          + ", ".join(f"{c}={i['status']}" for c, i in inspected.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
