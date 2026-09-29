#!/usr/bin/env python
"""Read-only disk audit of TCGA -> CPTAC external validation (TCGA-audit analogue).

Reports, per CPTAC cohort on disk: raw DICOM, manifests, case->slide mapping, tile
caches, Full TITAN and EAF WSI caches, and EAF-generation readiness; and, per
candidate TCGA->CPTAC task: train/test counts, class balance, embedding coverage,
label_equivalence judgement and exclusion reasons. Only writes JSON + CSV under
$EAF_WSI_ROOT/results/audits/cptac/ (or --out-dir).

Usage:
    export EAF_WSI_ROOT=<path-to-WSI-store>
    python scripts/evaluation/audit_cptac_external.py
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.wsi.layout import StoreLayout  # noqa: E402
from src.wsi_pipeline import cptac_audit as ca  # noqa: E402


def registry_declarations():
    """external_v1 task declarations (on-disk cohort names) and the src01_keep15 representation."""
    from src.wsi_pipeline import metadata_registry as mr
    datasets = mr.load_datasets()
    cohort_of = {d.dataset_id: d.cache_cohort for d in datasets.values()}
    tasks = []
    for t in mr.load_tasks().values():
        if getattr(t, "benchmark_family", None) != "external":
            continue
        test = t.test_datasets[0]
        tasks.append({
            "task_id": t.task_id,
            "train_cohorts": [cohort_of[d] for d in t.train_datasets],
            "test_cohort": cohort_of[test],
            "train_columns": {cohort_of[d]: t.raw_target_columns[d] for d in t.train_datasets},
            "test_column": t.raw_target_columns[test],
        })
    rep = mr.load_representations().get(ca.EAF_VARIANT)
    rep_d = {k: getattr(rep, k, None) for k in ("wsi_eaf_checkpoint", "wsi_eaf_checkpoint_sha256",
                                                "tile_eaf_checkpoint", "tile_eaf_checkpoint_sha256")} if rep else None
    return tasks, {k: v for k, v in (rep_d or {}).items() if v}


def print_summary(rep: dict) -> None:
    print(f"CPTAC external audit, root={rep['root']}")
    print(f"{'cohort':11} {'dcm':>5} {'series':>6} {'manif':>5} {'cases':>5} {'multi':>5} {'excl':>4} "
          f"{'fullTITAN':>9} {'tilePruned':>10} {'eafWSI':>6} {'labelTasks':>10}")
    for c, r in rep["cohorts"].items():
        print(f"{c:11} {r['raw']['dcm_files']:5} {r['raw']['series_dirs']:6} {r['manifest_slides']:5} "
              f"{r['manifest_cases']:5} {r['cases_with_multiple_slides']:5} {r['excluded_series_no_mpp']:4} "
              f"{r['full_titan_slides']:9} {r['pruned_tile_slides']:10} {r['eaf_wsi_slides']:6} "
              f"{len(r['label_tasks_on_disk']):10}")
    print(f"tile variants: {rep['tile_variants']}; extended CPTAC raw dirs (not audited): "
          f"{rep['cptac_extended_raw_dirs_not_audited']}")
    print(f"duplicate-row bug: {rep['duplicate_row_bug']['status']} "
          f"(on disk {rep['duplicate_row_bug']['duplicate_label_rows_on_disk']}, "
          f"documented {rep['duplicate_row_bug']['documented_duplicate_rows_16b']})")
    print("\nCandidate tasks (train TCGA -> test CPTAC): N slides/patients, classes, full/eaf coverage")
    for t in rep["tasks"]:
        if not t["is_candidate"]:
            continue
        tr, te = t["train"], t["test"]
        print(f"  {t['test_cohort']}/{t['canonical_task']} [{t['declared_task_id'] or 'undeclared'}]"
              f" equiv={t['label_equivalence']}")
        print(f"    train {'+'.join(t['train_cohorts'])}: S={tr['n_slides']} P={tr['n_patients']} "
              f"{tr['class_counts_slides']} full={tr['n_slides_full_embedding']} eaf={tr['n_slides_eaf_embedding']}")
        print(f"    test  {t['test_cohort']}: S={te['n_slides']} P={te['n_patients']} slides={te['class_counts_slides']} "
              f"patients={te['class_counts_patients']} full={te['n_slides_full_embedding']} "
              f"eaf={te['n_slides_eaf_embedding']} dupRows={te['duplicate_label_rows']}")
        print(f"    evaluable full={t['evaluable_full_arm']} eaf={t['evaluable_eaf_arm']}; "
              f"reasons: {t['exclusion_reasons']}")
    others = [f"{t['test_cohort']}/{t['canonical_task']}" for t in rep["tasks"] if not t["is_candidate"]]
    print(f"\nNon-candidate label tasks (no counterpart on the other side) ({len(others)}): {others}")
    g = rep["eaf_generation"]
    print("\nEAF-TITAN generation for CPTAC:")
    for k in ("wsi_checkpoint", "tile_checkpoint"):
        print(f"  {k}: present={g[k]['present']} sha_matches_registry={g[k]['sha_matches_registry']}")
    for c, v in g["per_cohort"].items():
        print(f"  {c}: full={v['full_titan_slides']} pruned_tile={v['pruned_tile_slides']} "
              f"full_missing_pruned={v['full_slides_missing_pruned_tile']}")
    print(f"  existing CPTAC EAF WSI cache: {g['existing_cptac_eaf_wsi_cache']}; ready_to_export={g['ready_to_export']}")
    print(f"\nDiscrepancies ({len(rep['discrepancies'])}):")
    for d in rep["discrepancies"]:
        print("  -", d)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None, help="defaults to $EAF_WSI_ROOT")
    ap.add_argument("--out-dir", default=None, help="default: <root>/results/audits/cptac")
    ap.add_argument("--cohort", action="append", default=None, help="CPTAC-XXX (default: discovered on disk)")
    ap.add_argument("--tiny-class-patients", type=int, default=10)
    ap.add_argument("--no-registry", action="store_true")
    args = ap.parse_args(argv)
    root = StoreLayout.from_root(args.data_root).root
    if not root.is_dir():
        print(f"EAF_WSI_ROOT does not exist: {root}", file=sys.stderr)
        return 2
    tasks, rep_d = ([], None) if args.no_registry else registry_declarations()
    report = ca.audit_cptac(root, registry_tasks=tasks, registry_rep=rep_d, cohorts=args.cohort,
                            tiny_class_patients=args.tiny_class_patients)
    out = Path(args.out_dir) if args.out_dir else root / "results" / "audits" / "cptac"
    out.mkdir(parents=True, exist_ok=True)
    (out / "cptac_audit.json").write_text(ca.dumps(report))
    for name, fields, rows in (("cptac_audit_cohorts.csv", ca.COHORT_CSV_FIELDS, ca.cohort_csv_rows(report)),
                               ("cptac_audit_tasks.csv", ca.TASK_CSV_FIELDS, ca.task_csv_rows(report))):
        with (out / name).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    print_summary(report)
    print(f"\nWrote {out}/cptac_audit.json, cptac_audit_cohorts.csv, cptac_audit_tasks.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
