#!/usr/bin/env python
"""Read-only disk audit of TCGA WSI cohorts (BRCA, COAD, READ, STAD, LUAD, LUSC).

Inspects the real files under $EAF_WSI_ROOT (raw slides, audited manifests,
full TITAN cache, Tile-EAF caches, WSI-EAF checkpoints/embeddings, label
files) and reports per cohort and per task what is present and what is
missing. Registry declarations (tasks.toml, representations.toml) are used
only to report discrepancies against disk. The only thing written is
JSON + CSV under $EAF_WSI_ROOT/results/audits/tcga/ (or --out-dir).

Usage:
    export EAF_WSI_ROOT=/data2/home/vcivale/data/WSI
    python scripts/evaluation/audit_tcga_wsi.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.wsi.layout import StoreLayout  # noqa: E402
from src.wsi_pipeline import metadata_registry as mr  # noqa: E402
from src.wsi_pipeline.tcga_audit import (  # noqa: E402
    COHORT_CSV_FIELDS, DEFAULT_COHORTS, TASK_CSV_FIELDS, audit_tcga, cohort_csv_rows, task_csv_rows,
)


def registry_declarations(cohorts):
    """cohort -> declared TCGA label columns, and wsi_eaf_variant_id -> tile variant."""
    datasets = mr.load_datasets()
    tasks = mr.load_tasks()
    cohort_of = {d.dataset_id: d.cache_cohort for d in datasets.values() if d.source_family == "tcga"}
    declared: dict[str, set[str]] = {c: set() for c in cohorts}
    for task in tasks.values():
        for ds_id, column in task.raw_target_columns.items():
            cohort = cohort_of.get(ds_id)
            if cohort in declared:
                declared[cohort].add(column)
    variants = {}
    for rep in mr.load_representations().values():
        if rep.wsi_eaf_variant_id and rep.condition != "FF":
            variants[rep.wsi_eaf_variant_id] = rep.wsi_trained_with_tile_variant_id or rep.tile_eaf_variant_id
    return {c: sorted(v) for c, v in declared.items()}, variants


def print_summary(report: dict) -> None:
    print(f"TCGA WSI audit, root={report['root']}")
    hdr = f"{'cohort':10} {'raw':>5} {'manif':>5} {'excl':>4} {'fullTITAN':>9} {'tilePruned':>10} {'patients':>8}"
    print(hdr)
    pruned = report["primary_eaf_tile_source"]
    for c, r in report["cohorts"].items():
        tp = r["tile_eaf_cache_slides"].get(pruned, 0) if pruned else 0
        print(f"{c:10} {r['raw_wsi_files']:5} {r['manifest_audited_slides']:5} {r['manifest_excluded_slides']:4} "
              f"{r['full_titan_cache_slides']:9} {tp:10} {r['n_patients_universe']:8}")
    print(f"EAF tile source: {pruned}; EAF WSI embedding caches with TCGA: "
          f"{report['wsi_eaf_embedding_caches_with_tcga'] or 'none'}")
    print("\nTasks (cohort/task: slides, patients, classes, missing full / EAF tile / EAF wsi)")
    for r in report["cohorts"].values():
        for t, s in r["tasks"].items():
            flag = " SINGLE-CLASS" if s["single_class"] else ""
            print(f"  {s['cohort']}/{t}: N={s['n_slides']} P={s['n_patients']} {s['class_counts']} "
                  f"miss[full={s['n_missing_full_embedding']}, eafTile={s['n_missing_eaf_tile_source']}, "
                  f"eafWSI={s['n_missing_eaf_wsi_embedding']}]{flag}")
    print("\nWSI-EAF compat:")
    for v, e in report["wsi_eaf_compat"].items():
        print(f"  {v}: ckpt={e['checkpoint_on_disk']} tile={e['pruned_tile_cache']} "
              f"ready_to_infer={e['ready_to_infer_all_cohorts']} precomputed_TCGA_embeddings={e['tcga_embeddings_precomputed']}")
    print(f"\nDiscrepancies ({len(report['discrepancies'])}):")
    for d in report["discrepancies"]:
        print("  -", d)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None, help="defaults to $EAF_WSI_ROOT")
    ap.add_argument("--out-dir", default=None, help="default: <root>/results/audits/tcga")
    ap.add_argument("--cohort", action="append", default=None)
    ap.add_argument("--no-registry", action="store_true", help="skip tasks.toml/representations.toml comparison")
    args = ap.parse_args(argv)

    root = StoreLayout.from_root(args.data_root).root
    if not root.is_dir():
        print(f"EAF_WSI_ROOT does not exist: {root}", file=sys.stderr)
        return 2
    cohorts = tuple(args.cohort or DEFAULT_COHORTS)
    declared_tasks = declared_variants = None
    if not args.no_registry:
        declared_tasks, declared_variants = registry_declarations(cohorts)
    report = audit_tcga(root, cohorts, declared_tasks=declared_tasks, declared_variants=declared_variants)

    out_dir = Path(args.out_dir) if args.out_dir else root / "results" / "audits" / "tcga"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tcga_audit.json").write_text(json.dumps(report, indent=2, sort_keys=True, default=list))
    for name, fields, rows in (("tcga_audit_cohorts.csv", COHORT_CSV_FIELDS, cohort_csv_rows(report)),
                               ("tcga_audit_tasks.csv", TASK_CSV_FIELDS, task_csv_rows(report))):
        with (out_dir / name).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    print_summary(report)
    print(f"\nWrote {out_dir}/tcga_audit.json, tcga_audit_cohorts.csv, tcga_audit_tasks.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
