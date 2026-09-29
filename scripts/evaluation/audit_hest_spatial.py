#!/usr/bin/env python
"""Read-only disk audit of the HEST biological/spatial benchmark (Full CONCH v1.5 + TITAN vs EAF final).

Inspects the real files under $EAF_WSI_ROOT: prepared HEST spot dataset, expression matrix, GMT programs,
per-spot Tile-level embeddings (Full CONCH v1.5 vs Tile-EAF src02_keep15), WSI-level (TITAN / WSI-EAF src01_keep15)
outputs, Full<->EAF pairing, QC, leakage declarations and earlier exploratory results (design only, never metric
values).  The only thing written is JSON + CSV under $EAF_WSI_ROOT/results/audits/hest_spatial/ (or --out-dir).

Usage:
    export EAF_WSI_ROOT=/data2/home/vcivale/data/WSI OMP_NUM_THREADS=8
    python scripts/evaluation/audit_hest_spatial.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from src.wsi_pipeline import hest_audit as ha  # noqa: E402


def program_rows(report: dict) -> list[dict]:
    rows = []
    for gmt, pa in report.get("programs", {}).items():
        for name, p in pa["programs"].items():
            rows.append(dict(gmt=gmt, program=name, source=p["source"], n_genes_declared=p["n_genes_declared"],
                             n_present_in_expression=p["n_present_in_expression"], overlap_fraction=round(p["overlap_fraction"], 4),
                             n_usable=p.get("n_usable"), coverage=round(p.get("coverage", 0.0), 4), status=p["status"],
                             n_constant_in_train=len(p.get("constant_in_train", [])),
                             missing_genes=";".join(p["missing_genes"]),
                             genes_all_zero_by_cohort=json.dumps(p.get("genes_all_zero_in_cohort", {})),
                             slides_target_undefined_by_split=json.dumps(p.get("slides_target_undefined_by_split", {}))))
    return rows


def representation_rows(report: dict) -> list[dict]:
    rows = []
    t = report["representations_tile"]
    for label, level, e in (("Full CONCH v1.5", "tile/spot", t["full_conch_v15_tile"]), ("Tile-EAF src02_keep15", "tile/spot", t["eaf_tile_src02_keep15"]),
                            ("Full TITAN", "slide", report["representations_wsi"]["full_titan_slide_embeddings"]),
                            ("WSI-EAF src01_keep15", "slide", report["representations_wsi"]["eaf_wsi_slide_embeddings"])):
        rows.append(dict(method=label, level=level, exists=e.get("exists"), path=e.get("path"), n_rows=e.get("n_rows"), dim=e.get("dim"),
                         rows_equal_csv_in_order=e.get("rows_equal_csv_in_order"), rows_nonfinite=e.get("rows_nonfinite"),
                         rows_zero_norm=e.get("rows_zero_norm"), csv_ids_missing=e.get("csv_ids_missing_from_embeddings"),
                         size_bytes=e.get("size_bytes")))
    return rows


def print_summary(r: dict) -> None:
    print(f"\nHEST spatial audit  root={r['root']}  protocol={r['protocol_id']}")
    t = r["totals"]
    print(f"dataset: {t['n_patients']} patients / {t['n_slides']} slides / {t['n_spots']} spots; cohorts={t['cohorts']}; niche-annotated spots={t['niche_annotated_spots']}")
    print(f"provenance: release={r['provenance']['release']} recorded_sample_ids={r['provenance']['n_sample_ids_recorded']} stale={r['provenance']['stale_files']}")
    print(f"patient-disjoint verified from ids: {r['split']['patient_disjoint_verified']}  split.json consistent: {r['split']['split_json'].get('consistent_with_spots')}")
    print("\nsplit counts (cohort, split, patients, slides, spots):")
    print(pd.DataFrame(r["split_counts"]).to_string(index=False))
    g = r["geometry"]
    print(f"\ngeometry: organ/cohort={g['organ_counts_by_cohort']} tech={g['st_technology_by_cohort']}")
    print(f"  coords==patch store on {g.get('slides_true_coords_equal_patch_store')}/{g['n_slides']} slides; coords==st obsm['spatial'] on {g.get('slides_true_coords_equal_st_obsm_spatial')}; "
          f"n_patches==n_spots on {g['n_spots_csv_equals_n_patches_slides']}")
    for c, v in g["resolution_summary_by_cohort"].items():
        print(f"  {c}: {v}")
    e = r["expression"]
    if not e.get("skipped"):
        print(f"\nexpression: shape={e['shape']} {e['dtype']} genes_ensembl_fraction={e['genes_ensembl_fraction']:.3f} state={e['normalization_state']}")
        print(f"  rows==spots.csv in order: {e['rows_equal_spots_csv_in_order']}  nonfinite={e['nonfinite_values']} negative={e['negative_values']} zero-library={e['zero_library_spots']}")
        print(f"  genes measured per cohort: {e['genes_measured_per_cohort']}")
        print(f"  low quality by split: {json.dumps(e['low_quality_by_split'])}")
    print("\nprograms:")
    print(pd.DataFrame(program_rows(r)).drop(columns=["missing_genes", "source"]).to_string(index=False) if r.get("programs") else "  (expression skipped)")
    print("\nrepresentations:")
    print(pd.DataFrame(representation_rows(r)).drop(columns=["path"]).to_string(index=False))
    print("\npairing (tile):", json.dumps({k: v for k, v in r["pairing_tile"].items() if k != "coordinates"}))
    w = r["representations_wsi"]
    print(f"\nWSI level: raw WSIs {w['raw_wsi_present']['n_present']}/{w['raw_wsi_present']['n_expected']}; grid caches for eval slides: {w['grid_caches_containing_eval_slides']}")
    print("\nfeasibility:")
    print(json.dumps(r["feasibility"], indent=2))
    print("\nleakage:", json.dumps(r["leakage_audit"], indent=1)[:1500])
    print("\ndiscrepancies:")
    for d in r["discrepancies"]:
        print("  -", d)
    print("blockers:")
    for b in r["blockers"]:
        print("  -", b)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=None, help="default: $EAF_WSI_ROOT")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: <root>/results/audits/hest_spatial")
    ap.add_argument("--dataset-id", default=ha.DATASET_ID)
    ap.add_argument("--experiment-id", default=ha.EXPERIMENT_ID)
    ap.add_argument("--variant-id", default=ha.VARIANT_ID)
    ap.add_argument("--seed", type=int, default=ha.SEED)
    ap.add_argument("--skip-expression", action="store_true", help="skip the (slow) streamed pass over expression.npz")
    ap.add_argument("--no-checkpoint-sha", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    root_value = a.root or os.environ.get("EAF_WSI_ROOT")
    if not root_value:
        raise SystemExit("Set EAF_WSI_ROOT or --root")
    root = Path(root_value).expanduser().resolve()
    repo = Path(__file__).resolve().parents[2]
    out_dir = a.out_dir or root / "results/audits/hest_spatial"
    report = ha.audit_hest(root, repo, dataset_id=a.dataset_id, experiment_id=a.experiment_id, variant=a.variant_id, seed=a.seed,
                           skip_expression=a.skip_expression, verbose=not a.quiet, with_checkpoint_sha=not a.no_checkpoint_sha)
    geo = report.pop("_geometry_table", None)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hest_spatial_audit.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    ha.write_csv(out_dir / "split_counts.csv", report["split_counts"], ["cohort", "split", "n_patients", "n_slides", "n_spots"])
    ha.write_csv(out_dir / "evaluation_table_slide_level.csv", report["evaluation_table"]["slide_level_wsi"])
    if geo is not None:
        geo.to_csv(out_dir / "per_slide.csv", index=False)
    ha.write_csv(out_dir / "programs.csv", program_rows(report))
    ha.write_csv(out_dir / "representations.csv", representation_rows(report))
    ha.write_csv(out_dir / "findings_flat.csv", ha.flat_rows(report), ["key", "value"])
    print_summary(report)
    print(f"\nwrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
