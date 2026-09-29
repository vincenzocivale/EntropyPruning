"""TCGA-CDR (Liu et al., Cell 2018) parsing and TCGA survival-cohort audit logic.

Pure logic, no network. The xlsx reader uses only the standard library (openpyxl is not
installed in eaf_env). Nothing here looks at model performance.
"""
from __future__ import annotations

import math
import re
import statistics
import zipfile
from collections import Counter
from typing import Any, Iterable, Mapping, Sequence
from xml.etree import ElementTree as ET

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
RNS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
PKG_RNS = "{http://schemas.openxmlformats.org/package/2006/relationships}"

COHORTS = ("TCGA-BRCA", "TCGA-COAD", "TCGA-READ", "TCGA-STAD", "TCGA-LUAD", "TCGA-LUSC")
CDR_TYPES = tuple(c.split("-")[1] for c in COHORTS)
ENDPOINTS = ("PFI", "OS", "DSS")
ENDPOINT_ROLE = {"PFI": "primary", "OS": "secondary", "DSS": "supplementary_only"}
ENDPOINT_COLUMNS = tuple(c for e in ENDPOINTS for c in (e, f"{e}.time"))
INFO_COLUMNS = ("age_at_initial_pathologic_diagnosis", "gender", "ajcc_pathologic_tumor_stage", "clinical_stage")
OUTPUT_COLUMNS = ("bcr_patient_barcode", "type", *ENDPOINT_COLUMNS, *INFO_COLUMNS)

# Frozen a-priori eligibility rule (fixed before any performance was seen).
MIN_EVENTS_EXCLUDED = 20      # < 20 events -> excluded
MIN_EVENTS_PRIMARY = 40       # >= 40 -> primary, 20..39 -> secondary_low_power

# Liu et al. 2018, Table 3 rows for the six cohorts, as extracted from the PMC full text
# (PMC6066282). "caution" = starred in the paper's Table 3; use/N/events are quoted verbatim.
CDR_PAPER_TABLE3 = {
    "BRCA": {"N": 1097, "OS": {"use": "recommended_with_caution", "events": 151}, "PFI": {"use": "recommended", "events": 145},
             "DSS": {"use": "recommended_with_caution_approximate", "events": 83},
             "paper_explanation": "need a longer follow-up for OS and DSS"},
    "COAD": {"N": 459, "OS": {"use": "recommended", "events": 102}, "PFI": {"use": "recommended", "events": 123},
             "DSS": {"use": "recommended_approximate", "events": 64}, "paper_explanation": ""},
    "READ": {"N": 170, "OS": {"use": "recommended_with_caution", "events": 26}, "PFI": {"use": "recommended", "events": 39},
             "DSS": {"use": "recommended_with_caution_approximate", "events": 15},
             "paper_explanation": "need a longer follow-up for OS, DSS, and DFI; number of events for DFI is too small"},
    "STAD": {"N": 443, "OS": {"use": "recommended", "events": 172}, "PFI": {"use": "recommended", "events": 143},
             "DSS": {"use": "recommended_approximate", "events": 103}, "paper_explanation": ""},
    "LUAD": {"N": 522, "OS": {"use": "recommended", "events": 188}, "PFI": {"use": "recommended", "events": 213},
             "DSS": {"use": "recommended_approximate", "events": 116}, "paper_explanation": ""},
    "LUSC": {"N": 504, "OS": {"use": "recommended", "events": 219}, "PFI": {"use": "recommended", "events": 149},
             "DSS": {"use": "recommended_approximate", "events": 91}, "paper_explanation": ""},
}
# DSS is a surrogate: TCGA-CDR_Notes sheet + paper text (event = dead AND tumor_status WITH TUMOR).
DSS_GENERAL_CAVEAT = ("DSS is only approximated in TCGA-CDR (event = vital_status Dead and tumor_status WITH TUMOR); a patient "
                      "with tumour who died of other causes counts as an event. Relatively accurate only for CESC, PAAD, UVM.")


# --------------------------------------------------------------------------------------
# minimal xlsx reader
# --------------------------------------------------------------------------------------
def _col_index(ref: str) -> int:
    letters = re.match(r"[A-Z]+", ref).group(0)  # type: ignore[union-attr]
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n - 1


def _si_text(si: ET.Element) -> str:
    return "".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t"))


def xlsx_sheet_names(path: Any) -> list[str]:
    with zipfile.ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
    return [s.get("name") for s in wb.find("m:sheets", NS)]  # type: ignore[union-attr]


def read_xlsx_sheet(path: Any, sheet_name: str) -> list[list[str | None]]:
    """Return a dense list of rows (cells as strings; error cells such as #N/A and blanks -> None)."""
    with zipfile.ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rid = next((s.get(RNS) for s in wb.find("m:sheets", NS) if s.get("name") == sheet_name), None)  # type: ignore[union-attr]
        if rid is None:
            raise KeyError(f"sheet {sheet_name!r} not in workbook")
        target = next(r.get("Target") for r in rels if r.get("Id") == rid)
        target = target.lstrip("/")
        member = target if target.startswith("xl/") else f"xl/{target}"
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            shared = [_si_text(si) for si in root.findall("m:si", NS)]
        sheet = ET.fromstring(z.read(member))
    rows: list[list[str | None]] = []
    for row in sheet.find("m:sheetData", NS).iter(f"{{{NS['m']}}}row"):  # type: ignore[union-attr]
        cells: dict[int, str | None] = {}
        for c in row.findall("m:c", NS):
            t = c.get("t")
            v = c.find("m:v", NS)
            if t == "inlineStr":
                val: str | None = _si_text(c.find("m:is", NS)) if c.find("m:is", NS) is not None else None
            elif v is None or v.text is None:
                val = None
            elif t == "s":
                val = shared[int(v.text)]
            elif t == "e":
                val = None
            elif t == "b":
                val = v.text
            else:
                val = v.text
            cells[_col_index(c.get("r"))] = val
        width = (max(cells) + 1) if cells else 0
        rows.append([cells.get(i) for i in range(width)])
    return rows


def sheet_text_cells(rows: Iterable[Sequence[str | None]]) -> list[str]:
    return [c for r in rows for c in r if c]


def rows_to_records(rows: Sequence[Sequence[str | None]]) -> tuple[list[str], list[dict[str, str | None]]]:
    """First non-empty row = header; columns with an empty header (e.g. the CDR row-index column) are dropped."""
    header_row = next((r for r in rows if any(r)), None)
    if header_row is None:
        return [], []
    start = rows.index(header_row) + 1  # type: ignore[arg-type]
    keep = [(i, h.strip()) for i, h in enumerate(header_row) if h and h.strip()]
    recs = []
    for r in rows[start:]:
        rec = {h: (r[i] if i < len(r) else None) for i, h in keep}
        if any(v not in (None, "") for v in rec.values()):
            recs.append(rec)
    return [h for _, h in keep], recs


# --------------------------------------------------------------------------------------
# CDR extraction
# --------------------------------------------------------------------------------------
def _num(s: Any) -> float | None:
    if s is None:
        return None
    try:
        v = float(str(s).strip())
    except ValueError:
        return None
    return None if math.isnan(v) else v


def _fmt_num(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else repr(v)


def extract_cdr_subset(records: Sequence[Mapping[str, str | None]], types: Iterable[str] = CDR_TYPES) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Subset to ``types``; original CDR column names; endpoint cells numeric or empty ('' = missing)."""
    types = tuple(types)
    missing_cols = [c for c in OUTPUT_COLUMNS if records and c not in records[0]]
    required_missing = [c for c in OUTPUT_COLUMNS if c in missing_cols and c not in INFO_COLUMNS]
    if required_missing:
        raise ValueError(f"required CDR columns absent: {required_missing}")
    out: list[dict[str, str]] = []
    non_numeric: Counter[str] = Counter()
    for r in records:
        typ = (r.get("type") or "").strip()
        if typ not in types:
            continue
        row: dict[str, str] = {}
        for c in OUTPUT_COLUMNS:
            v = r.get(c)
            if c in ENDPOINT_COLUMNS:
                n = _num(v)
                if n is None and v not in (None, ""):
                    non_numeric[c] += 1
                row[c] = "" if n is None else _fmt_num(n)
            else:
                row[c] = "" if v is None else str(v).strip()
        out.append(row)
    info = {"absent_info_columns": missing_cols, "non_numeric_endpoint_tokens": dict(non_numeric)}
    return out, info


# --------------------------------------------------------------------------------------
# barcodes / embeddings
# --------------------------------------------------------------------------------------
def patient_of(barcode: str) -> str:
    return barcode[:12]


def sample_type_of(barcode: str) -> str | None:
    parts = barcode.split("-")
    return parts[3][:2] if len(parts) > 3 and len(parts[3]) >= 2 else None


def is_tumour_slide(barcode: str) -> bool:
    st = sample_type_of(barcode)
    return st is not None and st.isdigit() and 1 <= int(st) <= 9


def slide_barcode(stem: str) -> str:
    """'TCGA-3C-AALI-01Z-00-DX1.<uuid>' -> 'TCGA-3C-AALI-01Z-00-DX1'."""
    return stem.split(".")[0]


# --------------------------------------------------------------------------------------
# audit
# --------------------------------------------------------------------------------------
def valid_endpoint(time: str | None, event: str | None) -> bool:
    t, e = _num(time), _num(event)
    return t is not None and e is not None and t > 0 and e in (0.0, 1.0)


def eligibility(n_events: int) -> str:
    if n_events < MIN_EVENTS_EXCLUDED:
        return "excluded"
    if n_events < MIN_EVENTS_PRIMARY:
        return "secondary_low_power"
    return "primary"


def _median(xs: Sequence[float]) -> float | None:
    return float(statistics.median(xs)) if xs else None


def audit_cohort(cohort: str, cdr_rows: Sequence[Mapping[str, str]], full_stems: Iterable[str], eaf_stems: Iterable[str]) -> dict[str, Any]:
    typ = cohort.split("-")[1]
    cdr = [r for r in cdr_rows if r["type"] == typ]
    bc = Counter(r["bcr_patient_barcode"] for r in cdr)
    dups = sorted(b for b, n in bc.items() if n > 1)
    by_pat: dict[str, Mapping[str, str]] = {}
    for r in cdr:
        by_pat.setdefault(r["bcr_patient_barcode"], r)  # first occurrence; duplicates reported

    def split(stems: Iterable[str]) -> tuple[set[str], set[str]]:
        tum, non = set(), set()
        for s in stems:
            b = slide_barcode(s)
            (tum if is_tumour_slide(b) else non).add(s)
        return tum, non

    full_t, full_n = split(full_stems)
    eaf_t, eaf_n = split(eaf_stems)
    pat_slides = lambda ss: Counter(patient_of(slide_barcode(s)) for s in ss)  # noqa: E731
    full_ps, eaf_ps = pat_slides(full_t), pat_slides(eaf_t)
    full_p, eaf_p = set(full_ps), set(eaf_ps)
    both = full_p & eaf_p
    in_cdr = set(by_pat)
    multi = Counter(full_ps[p] for p in both)
    info: dict[str, Any] = {
        "cohort": cohort, "cdr_type": typ, "n_cdr_rows": len(cdr), "n_cdr_patients": len(in_cdr),
        "cdr_duplicate_patients": len(dups), "cdr_duplicate_barcodes": dups[:20],
        "full_tumour_slides": len(full_t), "full_nontumour_slides": len(full_n),
        "eaf_tumour_slides": len(eaf_t), "eaf_nontumour_slides": len(eaf_n),
        "nontumour_sample_types": dict(Counter(sample_type_of(slide_barcode(s)) for s in full_n | eaf_n)),
        "n_full_patients": len(full_p), "n_eaf_patients": len(eaf_p), "n_both_patients": len(both),
        "full_eaf_tumour_slide_sets_identical": full_t == eaf_t,
        "full_eaf_all_slide_sets_identical": (full_t | full_n) == (eaf_t | eaf_n),
        "full_eaf_patient_sets_identical": full_p == eaf_p,
        "slides_only_in_full": len(full_t - eaf_t), "slides_only_in_eaf": len(eaf_t - full_t),
        "patients_with_embedding_not_in_cdr": len(both - in_cdr),
        "cdr_patients_without_both_embeddings": len(in_cdr - both),
        "wsi_per_patient_distribution": {str(k): v for k, v in sorted(multi.items())},
        "patients_with_multiple_wsi": sum(v for k, v in multi.items() if k > 1),
        "max_wsi_per_patient": max(multi) if multi else 0,
    }
    endpoints = []
    for ep in ENDPOINTS:
        tcol = f"{ep}.time"
        valid = {p for p, r in by_pat.items() if valid_endpoint(r[tcol], r[ep])}
        miss_t = sum(1 for r in by_pat.values() if _num(r[tcol]) is None)
        miss_e = sum(1 for r in by_pat.values() if _num(r[ep]) is None)
        nonpos = sum(1 for r in by_pat.values() if _num(r[tcol]) is not None and _num(r[tcol]) <= 0)
        ana = valid & both
        ev = [int(float(by_pat[p][ep])) for p in ana]
        times = [float(by_pat[p][tcol]) for p in ana]
        cens = [t for t, e in zip(times, ev) if e == 0]
        n_ev = sum(ev)
        cls = eligibility(n_ev)
        reason = ""
        if cls == "excluded":
            reason = (f"{n_ev} events among {len(ana)} patients with Full+EAF embeddings and valid {ep} "
                      f"(< {MIN_EVENTS_EXCLUDED} events, frozen rule)")
        elif cls == "secondary_low_power":
            reason = f"{n_ev} events ({MIN_EVENTS_EXCLUDED}-{MIN_EVENTS_PRIMARY - 1}): low power, secondary only"
        endpoints.append({
            "cohort": cohort, "endpoint": ep, "role": ENDPOINT_ROLE[ep],
            "n_cdr_patients": len(in_cdr), "n_full_emb": len(in_cdr & full_p), "n_eaf_emb": len(in_cdr & eaf_p),
            "n_both_emb": len(in_cdr & both),
            "n_valid_in_cdr": len(valid), "n_missing_time": miss_t, "n_missing_event": miss_e, "n_nonpositive_time": nonpos,
            "n_events_in_cdr": sum(int(float(by_pat[p][ep])) for p in valid),
            "n_analysable": len(ana), "n_events": n_ev, "event_rate": (n_ev / len(ana)) if ana else None,
            "median_followup_days": _median(times), "max_followup_days": max(times) if times else None,
            "median_followup_censored_days": _median(cens), "max_followup_censored_days": max(cens) if cens else None,
            "eligibility": cls, "reason": reason,
            "cdr_use": (CDR_PAPER_TABLE3.get(typ, {}).get(ep, {}) or {}).get("use", ""),
        })
    return {"cohort_info": info, "endpoints": endpoints}
