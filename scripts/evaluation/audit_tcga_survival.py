#!/usr/bin/env python
"""Data-only audit of TCGA survival endpoints (TCGA-CDR) vs available Full/EAF WSI embeddings.

Cohorts BRCA/COAD/READ/STAD/LUAD/LUSC; endpoints PFI (primary), OS (secondary), DSS (supplementary only).
Patient id = first 12 chars of the TCGA barcode; only tumour slides (sample type 01-09) count.
Eligibility (frozen a priori, on events among patients with BOTH embeddings and a valid endpoint):
  < 20 events excluded; 20-39 secondary_low_power; >= 40 primary.
Read-only w.r.t. existing data; writes survival_audit.csv/.json to <root>/results/audits/tcga_survival/.
Never looks at model performance.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.wsi_pipeline import tcga_clinical as tc  # noqa: E402

FULL_DIR = "caches/wsi_eaf/tcga_v1/titan"
EAF_DIR = "caches/wsi_eaf/tcga_v1/src01_keep15"
CDR_CSV = "datasets/downstream/wsi_level/tcga_v1_clinical/tcga_cdr_survival.csv"
OUT_DIR = "results/audits/tcga_survival"


def list_stems(d: Path) -> set[str]:
    """Valid .npyd directory stores (need metadata.json) -> slide stems."""
    out = set()
    if d.is_dir():
        for p in d.iterdir():
            if p.name.endswith(".npyd") and p.is_dir() and (p / "metadata.json").is_file():
                out.add(p.name[: -len(".npyd")])
    return out


def run(root: Path, out_dir: Path | None = None, cohorts=tc.COHORTS, cdr_csv: Path | None = None) -> dict:
    cdr_csv = cdr_csv or root / CDR_CSV
    with cdr_csv.open() as f:
        cdr = list(csv.DictReader(f))
    report = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "cdr_csv": str(cdr_csv),
              "full_dir": FULL_DIR, "eaf_dir": EAF_DIR,
              "rule": {"excluded": f"< {tc.MIN_EVENTS_EXCLUDED} events", "secondary_low_power": f"{tc.MIN_EVENTS_EXCLUDED}-{tc.MIN_EVENTS_PRIMARY - 1} events",
                       "primary": f">= {tc.MIN_EVENTS_PRIMARY} events",
                       "basis": "events among patients with valid endpoint (time>0, event in {0,1}) AND >=1 tumour slide in both Full and EAF caches"},
              "roles": tc.ENDPOINT_ROLE, "cohorts": {}, "rows": []}
    for c in cohorts:
        full, eaf = list_stems(root / FULL_DIR / c), list_stems(root / EAF_DIR / c)
        res = tc.audit_cohort(c, cdr, full, eaf)
        report["cohorts"][c] = res["cohort_info"]
        report["rows"].extend(res["endpoints"])
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = report["rows"]
        with (out_dir / "survival_audit.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (out_dir / "survival_audit.json").write_text(json.dumps(report, indent=2))
    return report


def fmt(x, nd=1):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def print_summary(rep: dict) -> None:
    print(f"{'cohort':10} {'ep':4} {'role':18} {'cdr':>5} {'full':>5} {'eaf':>5} {'both':>5} {'valid':>5} {'anal':>5} {'ev':>4} {'rate':>5} {'medFU':>7} {'maxFU':>7} eligibility")
    for r in rep["rows"]:
        print(f"{r['cohort']:10} {r['endpoint']:4} {r['role']:18} {r['n_cdr_patients']:>5} {r['n_full_emb']:>5} {r['n_eaf_emb']:>5} "
              f"{r['n_both_emb']:>5} {r['n_valid_in_cdr']:>5} {r['n_analysable']:>5} {r['n_events']:>4} {fmt(r['event_rate'], 2):>5} "
              f"{fmt(r['median_followup_days'], 0):>7} {fmt(r['max_followup_days'], 0):>7} {r['eligibility']}" + (f"  [{r['reason']}]" if r["reason"] else ""))
    print()
    for c, i in rep["cohorts"].items():
        print(f"{c}: WSI tumour full/eaf={i['full_tumour_slides']}/{i['eaf_tumour_slides']} non-tumour full/eaf={i['full_nontumour_slides']}/{i['eaf_nontumour_slides']} "
              f"patients full/eaf/both={i['n_full_patients']}/{i['n_eaf_patients']}/{i['n_both_patients']} identical(tumour slides)={i['full_eaf_tumour_slide_sets_identical']} "
              f"multi-WSI patients={i['patients_with_multiple_wsi']} max={i['max_wsi_per_patient']} dist={i['wsi_per_patient_distribution']} "
              f"cdr_dups={i['cdr_duplicate_patients']} emb_not_in_cdr={i['patients_with_embedding_not_in_cdr']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=os.environ.get("EAF_WSI_ROOT"))
    ap.add_argument("--out-dir", help=f"default <root>/{OUT_DIR}")
    a = ap.parse_args(argv)
    if not a.root:
        ap.error("EAF_WSI_ROOT / --root required")
    root = Path(a.root)
    rep = run(root, Path(a.out_dir) if a.out_dir else root / OUT_DIR)
    print_summary(rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
