#!/usr/bin/env python
"""Read-only disk audit of the PathoBench downstream panel (Full CONCH1.5+TITAN vs frozen EAF src01_keep15).

Audits the frozen 13-task first tranche plus extension candidates against the REAL files
under $EAF_WSI_ROOT (raw slides, official k=all.tsv splits, Full/EAF caches). Never uses
model performance. Writes only NEW files under $EAF_WSI_ROOT/results/audits/pathobench_panel/
(or --out-dir): pathobench_audit.csv, panel_manifest_proposal.csv, pathobench_datasets.csv,
pathobench_audit.json.

Usage:
    export EAF_WSI_ROOT=<path-to-WSI-store>
    python scripts/evaluation/audit_pathobench_panel.py --probe-dicom
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.wsi.layout import StoreLayout  # noqa: E402
from src.wsi_pipeline import metadata_registry as mr  # noqa: E402
from src.wsi_pipeline.pathobench_panel_audit import (  # noqa: E402
    CSV_FIELDS, DATASET_CSV_FIELDS, MANIFEST_FIELDS, audit_pathobench_panel, panel_manifest_rows, write_csv,
)


def registry_view():
    datasets = mr.load_datasets()
    index = []
    for t in mr.load_tasks().values():
        keys = [datasets[d].pathobench_dataset_key for d in t.train_datasets if d in datasets and datasets[d].pathobench_dataset_key]
        index.append({"task_id": t.task_id, "task_type": t.task_type, "split_source": t.split_source,
                      "pathobench_keys": keys, "columns": list(t.raw_target_columns.values()) + [t.canonical_target]})
    ds = {d.dataset_id: {"raw_format": d.raw_format, "availability": d.availability} for d in datasets.values()}
    return index, ds


def print_summary(rep: dict) -> None:
    print(f"PathoBench panel audit, root={rep['root']} (probe_dicom={rep['probe_dicom']})")
    hdr = f"{'scope':19} {'dataset':13} {'task':28} {'type':10} {'samples':>7} {'cases':>5} {'fold':>11} {'elig':19} readiness"
    print(hdr)
    for r in rep["tasks"]:
        if r["scope"] == "not_in_scope" and not r["split_rows"]:
            print(f"{r['scope']:19} {r['dataset']:13} {r['task'][:28]:28} raw={r['raw_available']}")
            continue
        print(f"{r['scope']:19} {r['dataset']:13} {r['task'][:28]:28} {str(r['task_type']):10} {str(r['split_rows']):>7} "
              f"{str(r['split_unique_cases']):>5} {str(r['n_folds']) + '/' + str(r['fold_semantics'])[:8]:>11} "
              f"{str(r['eligibility_preview']):19} {r['readiness']}")
    print(f"\nDiscrepancies ({len(rep['discrepancies'])}):")
    for d in rep["discrepancies"]:
        print("  -", d)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None, help="defaults to $EAF_WSI_ROOT")
    ap.add_argument("--out-dir", default=None, help="default: <root>/results/audits/pathobench_panel")
    ap.add_argument("--no-registry", action="store_true", help="skip tasks.toml/datasets.toml comparison")
    ap.add_argument("--probe-dicom", action="store_true",
                    help="read one DICOM header per SM_ series of cptac_v1_ext (ContainerIdentifier) to map slide ids")
    ap.add_argument("--max-dicom-series", type=int, default=0, help="cap probed series (0 = all)")
    args = ap.parse_args(argv)

    root = StoreLayout.from_root(args.data_root).root
    if not root.is_dir():
        print(f"EAF_WSI_ROOT does not exist: {root}", file=sys.stderr)
        return 2
    index = ds = None
    if not args.no_registry:
        index, ds = registry_view()
    rep = audit_pathobench_panel(root, index, ds, probe_dicom=args.probe_dicom, max_dicom_series=args.max_dicom_series)

    out_dir = Path(args.out_dir) if args.out_dir else root / "results" / "audits" / "pathobench_panel"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "pathobench_audit.csv", CSV_FIELDS, rep["tasks"])
    write_csv(out_dir / "panel_manifest_proposal.csv", MANIFEST_FIELDS, panel_manifest_rows(rep))
    write_csv(out_dir / "pathobench_datasets.csv", DATASET_CSV_FIELDS, rep["datasets"])
    (out_dir / "pathobench_audit.json").write_text(json.dumps(rep, indent=2, sort_keys=True, default=str))
    print_summary(rep)
    print(f"\nWrote {out_dir}/pathobench_audit.csv, panel_manifest_proposal.csv, pathobench_datasets.csv, pathobench_audit.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
