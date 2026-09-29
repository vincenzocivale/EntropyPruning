#!/usr/bin/env python
"""Import the TCGA-CDR clinical survival table (Liu et al., Cell 2018) for six TCGA cohorts.

Reads TCGA-CDR-SupplementalTableS1.xlsx (sheet 'TCGA-CDR'), writes under $EAF_WSI_ROOT (or --root):
  sources/tcga_cdr/SHA256SUMS
  datasets/downstream/wsi_level/tcga_v1_clinical/tcga_cdr_survival.csv   (original CDR column names)
  datasets/downstream/wsi_level/tcga_v1_clinical/tcga_cdr_provenance.json
Refuses to overwrite existing outputs unless --overwrite. Optional --download fetches the xlsx from the GDC
publication page link (never invents data). No network is used otherwise.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.wsi_pipeline import tcga_clinical as tc  # noqa: E402

GDC_PAGE = "https://gdc.cancer.gov/about-data/publications/PanCan-Clinical-2018"
XLSX_URL = "https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81"
XLSX_NAME = "TCGA-CDR-SupplementalTableS1.xlsx"
PAPER_URL = "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6066282/"
PAPER_FILE = "pmc_PMC6066282.html"
SHEET = "TCGA-CDR"
NOTES_SHEET = "TCGA-CDR_Notes"
EXTRA_NOTES_SHEET = "ExtraEndpoints_Notes"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=300) as r, dest.open("wb") as f:
        f.write(r.read())


def run(xlsx: Path, out_dir: Path, sources_dir: Path, *, access_date: str, overwrite: bool = False,
        source_urls: dict | None = None) -> dict:
    csv_path, prov_path = out_dir / "tcga_cdr_survival.csv", out_dir / "tcga_cdr_provenance.json"
    if not overwrite and (csv_path.exists() or prov_path.exists()):
        raise FileExistsError(f"{out_dir} already has outputs; pass --overwrite to replace")
    rows = tc.read_xlsx_sheet(xlsx, SHEET)
    header, records = tc.rows_to_records(rows)
    subset, info = tc.extract_cdr_subset(records)
    notes = {}
    for name in (NOTES_SHEET, EXTRA_NOTES_SHEET):
        if name in tc.xlsx_sheet_names(xlsx):
            notes[name] = tc.sheet_text_cells(tc.read_xlsx_sheet(xlsx, name))
    out_dir.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tc.OUTPUT_COLUMNS))
        w.writeheader()
        w.writerows(subset)
    # SHA256SUMS over everything in the raw-source dir
    sums = []
    if sources_dir.is_dir():
        for p in sorted(sources_dir.iterdir()):
            if p.is_file() and p.name != "SHA256SUMS":
                sums.append(f"{sha256_file(p)}  {p.name}")
        (sources_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    per_type = {t: sum(1 for r in subset if r["type"] == t) for t in tc.CDR_TYPES}
    prov = {
        "source": "TCGA-CDR, Liu J et al., Cell 173(2):400-416 (2018), doi:10.1016/j.cell.2018.02.052",
        "urls": source_urls or {"gdc_publication_page": GDC_PAGE, "xlsx": XLSX_URL, "paper_fulltext_pmc": PAPER_URL},
        "access_date_utc": access_date,
        "xlsx_file": xlsx.name, "xlsx_sha256": sha256_file(xlsx), "xlsx_bytes": xlsx.stat().st_size,
        "sheet": SHEET, "sheets_in_workbook": tc.xlsx_sheet_names(xlsx),
        "rows_in_sheet": len(records), "rows_written": len(subset), "rows_per_type": per_type,
        "columns_in_sheet": header, "columns_written": list(tc.OUTPUT_COLUMNS), **info,
        "conventions": "original CDR column names/units; days as in CDR; event 1 = observed (death/progression), 0 = censored; "
                       "missing (#N/A or blank in the xlsx) written as empty; info columns are for information only",
        "cdr_recommended_endpoint_use": {
            "source": "Liu et al. 2018 Table 3 ('Assessment and Recommended Use of the Endpoints of OS, PFI, DFI, and DSS'), "
                      "extracted from the PMC full text, plus xlsx notes sheets",
            "per_type": tc.CDR_PAPER_TABLE3,
            "dss_general_caveat": tc.DSS_GENERAL_CAVEAT,
            "paper_text_general": "PFI recommended without reservation for 27/33 tumour types; OS and DSS for BRCA to be used with "
                                  "caution (need longer follow-up); for READ OS and DSS need a longer follow-up; DSS approximated "
                                  "for all tumour types except CESC, PAAD, UVM.",
            "endpoint_events_note": "'events' are the CDR paper's own event counts for the whole TCGA type (not our embedded subset)",
        },
        "notes_sheets_text": notes,
    }
    paper = sources_dir / PAPER_FILE
    if paper.exists():
        prov["paper_fulltext_sha256"] = sha256_file(paper)
    prov["sha256"] = sha256_file(csv_path)  # sha256 of tcga_cdr_survival.csv itself (what evaluators read)
    prov["csv_file"] = csv_path.name
    prov_path.write_text(json.dumps(prov, indent=2))
    return prov


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=os.environ.get("EAF_WSI_ROOT"))
    ap.add_argument("--xlsx", help="local TCGA-CDR-SupplementalTableS1.xlsx (default: <root>/sources/tcga_cdr/...)")
    ap.add_argument("--download", action="store_true", help=f"fetch {XLSX_URL} into sources/tcga_cdr if the file is absent")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if not a.root:
        ap.error("EAF_WSI_ROOT / --root required")
    root = Path(a.root)
    sources = root / "sources" / "tcga_cdr"
    xlsx = Path(a.xlsx) if a.xlsx else sources / XLSX_NAME
    if not xlsx.exists():
        if not a.download:
            ap.error(f"{xlsx} missing; download {XLSX_URL} (linked from {GDC_PAGE}) or pass --download")
        download(XLSX_URL, xlsx)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    prov = run(xlsx, root / "datasets/downstream/wsi_level/tcga_v1_clinical", sources, access_date=today, overwrite=a.overwrite)
    print(json.dumps({k: prov[k] for k in ("xlsx_sha256", "rows_in_sheet", "rows_written", "rows_per_type")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
