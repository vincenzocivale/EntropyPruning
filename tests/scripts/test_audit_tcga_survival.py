from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "audit_tcga_survival.py"
spec = importlib.util.spec_from_file_location("audit_tcga_survival", MODULE_PATH)
mod = importlib.util.module_from_spec(spec)
sys.modules["audit_tcga_survival"] = mod
spec.loader.exec_module(mod)  # type: ignore[union-attr]

from src.wsi_pipeline import tcga_clinical as tc


def _cdr_row(bc, typ, pfi, pt, os_="", ot="", dss="", dt=""):
    r = dict.fromkeys(tc.OUTPUT_COLUMNS, "")
    r.update(bcr_patient_barcode=bc, type=typ, PFI=str(pfi), **{"PFI.time": str(pt), "OS": str(os_), "OS.time": str(ot), "DSS": str(dss), "DSS.time": str(dt)})
    return r


def _store(root: Path, sub: str, cohort: str, stems):
    for s in stems:
        d = root / sub / cohort / f"{s}.npyd"
        d.mkdir(parents=True)
        (d / "metadata.json").write_text("{}")


def test_barcode_helpers():
    assert tc.patient_of("TCGA-AA-0001-01Z-00-DX1") == "TCGA-AA-0001"
    assert tc.is_tumour_slide("TCGA-AA-0001-01Z-00-DX1") and tc.is_tumour_slide("TCGA-AA-0001-09A-00-DX1")
    assert not tc.is_tumour_slide("TCGA-AA-0001-11A-00-DX1") and not tc.is_tumour_slide("TCGA-AA-0001-10A-00-DX1")


def test_eligibility_boundaries():
    assert [tc.eligibility(n) for n in (0, 19, 20, 39, 40, 500)] == ["excluded", "excluded", "secondary_low_power", "secondary_low_power", "primary", "primary"]
    assert tc.valid_endpoint("5", "1") and not tc.valid_endpoint("0", "1") and not tc.valid_endpoint("5", "2") and not tc.valid_endpoint("", "1")


def test_audit_cohort_counts():
    cdr = [_cdr_row(f"TCGA-AA-{i:04d}", "COAD", i % 2, 10 + i, i % 2, 10 + i) for i in range(1, 61)]
    cdr.append(_cdr_row("TCGA-AA-0001", "COAD", 1, 5))  # duplicate patient
    cdr.append(_cdr_row("TCGA-AA-0099", "COAD", 1, 0))  # invalid time
    cdr.append(_cdr_row("TCGA-BB-0001", "BRCA", 1, 5))  # other cohort ignored
    stems = [f"TCGA-AA-{i:04d}-01Z-00-DX1.U{i}" for i in range(1, 61)]
    stems.append("TCGA-AA-0001-01Z-00-DX2.UX")  # second WSI
    stems.append("TCGA-AA-0002-11A-00-DX1.UN")  # normal
    full = stems
    eaf = stems[:-2] + ["TCGA-AA-0001-01Z-00-DX2.UX"]  # EAF lacks the normal only
    res = tc.audit_cohort("TCGA-COAD", cdr, full, eaf)
    info = res["cohort_info"]
    assert info["cdr_duplicate_patients"] == 1 and info["n_cdr_patients"] == 61
    assert info["full_nontumour_slides"] == 1 and info["eaf_nontumour_slides"] == 0
    assert info["full_eaf_tumour_slide_sets_identical"] is True and info["full_eaf_all_slide_sets_identical"] is False
    assert info["patients_with_multiple_wsi"] == 1 and info["max_wsi_per_patient"] == 2
    pfi = next(e for e in res["endpoints"] if e["endpoint"] == "PFI")
    assert pfi["n_analysable"] == 60 and pfi["n_events"] == 30 and pfi["eligibility"] == "secondary_low_power"
    assert pfi["n_valid_in_cdr"] == 60  # AA-0099 has time 0
    dss = next(e for e in res["endpoints"] if e["endpoint"] == "DSS")
    assert dss["eligibility"] == "excluded" and "< 20 events" in dss["reason"] and dss["n_missing_time"] == 61


def test_run_end_to_end_tmp(tmp_path):
    root = tmp_path / "root"
    cdr = root / mod.CDR_CSV
    cdr.parent.mkdir(parents=True)
    rows = [_cdr_row(f"TCGA-AA-{i:04d}", "BRCA", 1, 10 + i, 1, 10 + i, 1, 10 + i) for i in range(1, 46)]
    with cdr.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tc.OUTPUT_COLUMNS))
        w.writeheader()
        w.writerows(rows)
    stems = [f"TCGA-AA-{i:04d}-01Z-00-DX1.U{i}" for i in range(1, 46)]
    _store(root, mod.FULL_DIR, "TCGA-BRCA", stems)
    _store(root, mod.EAF_DIR, "TCGA-BRCA", stems)
    rep = mod.run(root, root / mod.OUT_DIR, cohorts=("TCGA-BRCA",))
    assert all(r["eligibility"] == "primary" for r in rep["rows"])
    assert (root / mod.OUT_DIR / "survival_audit.csv").exists()
    assert json.loads((root / mod.OUT_DIR / "survival_audit.json").read_text())["cohorts"]["TCGA-BRCA"]["n_both_patients"] == 45
