"""CPTAC extended DICOM cohorts (ccRCC, GBM, HNSCC, OV, PDA, UCEC): header-only readiness audit (CPU-only).

Reads ONLY DICOM headers (``pydicom.dcmread(stop_before_pixels=True, specific_tags=...)``); never decodes
pixels, never renders, never writes into the raw tree. Groups instances into series (one series == one slide
pyramid: base VOLUME + resampled VOLUME levels + THUMBNAIL/LABEL/OVERVIEW), maps PathoBench split slides to
series by EXACT ContainerIdentifier equality only, computes per-task/per-fold coverage and the frozen
eligibility preview, and applies the readiness contract of :mod:`pathobench_readiness`.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

from src.wsi_pipeline import pathobench_readiness as pr

# cohort key -> (contract dataset id, raw dir name, PathoBench split family dir)
COHORTS: dict[str, tuple[str, str, str]] = {
    "ccrcc": ("cptac_ccrcc", "cptac_ccrcc", "cptac_ccrcc"),
    "gbm": ("cptac_gbm", "cptac_gbm", "cptac_gbm"),
    "hnscc": ("cptac_hnscc", "cptac_hnscc", "cptac_hnsc"),
    "ov": ("cptac_ov", "cptac_ov", "cptac_ov"),
    "pda": ("cptac_pda", "cptac_pda", "cptac_pda"),
    "ucec": ("cptac_ucec", "cptac_ucec", "cptac_ucec"),
}

# The pipeline (raw_manifest.py extension map, no TRIDENT DICOM path) has no DICOM SM reader/adapter.
PIPELINE_HAS_DICOM_ADAPTER = False
MPP_MIN, MPP_MAX = 0.05, 2.0  # um/px plausibility window for a valid MPP
MPP_VOLUME_TOL = 0.05  # relative tolerance PixelSpacing vs ImagedVolume/TotalPixelMatrix
ELIGIBLE_RANK = {"primary": 2, "secondary_low_power": 1, "excluded": 0}

HEADER_TAGS = [
    "PatientID", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "Modality", "ImageType",
    "SpecimenDescriptionSequence", "ContainerIdentifier", "Rows", "Columns", "TotalPixelMatrixColumns",
    "TotalPixelMatrixRows", "ImagedVolumeWidth", "ImagedVolumeHeight", "NumberOfFrames", "NumberOfOpticalPaths",
    "OpticalPathSequence", "SharedFunctionalGroupsSequence", "PixelSpacing", "InstanceNumber",
]

INSTANCE_COLUMNS = (
    "rel_path", "cohort", "patient_id", "study_uid", "series_uid", "sop_uid", "modality", "image_type", "role",
    "container_id", "specimen_id", "rows", "columns", "tpm_columns", "tpm_rows", "n_frames", "pixel_spacing_row_mm",
    "pixel_spacing_col_mm", "imaged_width_mm", "imaged_height_mm", "mpp_x", "mpp_y", "objective_power",
    "n_optical_paths", "transfer_syntax_uid", "codec", "error",
)
SERIES_COLUMNS = (
    "cohort", "series_uid", "patient_id", "study_uid", "container_id", "specimen_id", "series_dir", "n_instances",
    "n_volume", "n_thumbnail", "n_label", "n_overview", "n_other", "is_tissue", "base_rel_path", "base_image_type",
    "width", "height", "mpp_x", "mpp_y", "mpp_status", "objective_power", "n_optical_paths", "transfer_syntax_uid",
    "codec", "n_read_errors", "container_consistent",
)
MANIFEST_COLUMNS = (
    "slide_id", "case_id", "series_uid", "base_series_dir", "n_instances", "width", "height", "mpp_x", "mpp_y",
    "transfer_syntax", "matched_to_split", "tasks",
)


# --------------------------------------------------------------------------- header parsing
def classify_image_type(image_type) -> str:
    vals = [str(x).upper() for x in (image_type or [])]
    for role in ("VOLUME", "OVERVIEW", "LABEL", "THUMBNAIL"):
        if role in vals:
            return role
    return "OTHER"


def codec_of(ts_uid: str) -> str:
    ts = str(ts_uid or "")
    if ts in ("1.2.840.10008.1.2.4.90", "1.2.840.10008.1.2.4.91"):
        return "jpeg2000"
    if ts in ("1.2.840.10008.1.2.4.50", "1.2.840.10008.1.2.4.51", "1.2.840.10008.1.2.4.70"):
        return "jpeg"
    if ts in ("1.2.840.10008.1.2", "1.2.840.10008.1.2.1", "1.2.840.10008.1.2.2"):
        return "uncompressed"
    return "other" if ts else "unknown"


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _first_seq(ds, name):
    seq = ds.get(name)
    return seq[0] if seq else None


def mpp_from_header(pixel_spacing_mm, imaged_w_mm, imaged_h_mm, tpm_cols, tpm_rows):
    """Return (mpp_x, mpp_y, status). PixelSpacing is [row, col] in mm -> um/px. Cross-checked with the imaged volume."""
    ps = [_num(v) for v in (pixel_spacing_mm or [])]
    if len(ps) != 2 or None in ps or ps[0] <= 0 or ps[1] <= 0:
        # fallback: imaged volume / pixel matrix
        w, h, c, r = _num(imaged_w_mm), _num(imaged_h_mm), _num(tpm_cols), _num(tpm_rows)
        if w and h and c and r:
            mx, my = w / c * 1000.0, h / r * 1000.0
            return mx, my, "ok" if MPP_MIN <= mx <= MPP_MAX and MPP_MIN <= my <= MPP_MAX else "implausible"
        return None, None, "missing"
    my, mx = ps[0] * 1000.0, ps[1] * 1000.0
    if not (MPP_MIN <= mx <= MPP_MAX and MPP_MIN <= my <= MPP_MAX):
        return mx, my, "implausible"
    w, c = _num(imaged_w_mm), _num(tpm_cols)
    if w and c:
        vx = w / c * 1000.0
        if abs(vx - mx) / mx > MPP_VOLUME_TOL:
            return mx, my, "inconsistent_with_imaged_volume"
    return mx, my, "ok"


def read_instance_header(path: Path, raw_root: Path, cohort: str) -> dict[str, Any]:
    """Header-only read of one DICOM file (pixel data is never read)."""
    import pydicom  # local import: keeps module import light

    rel = os.path.relpath(path, raw_root)
    row: dict[str, Any] = {c: "" for c in INSTANCE_COLUMNS}
    row.update(rel_path=rel, cohort=cohort)
    try:
        ds = pydicom.dcmread(str(path), stop_before_pixels=True, specific_tags=HEADER_TAGS)
        it = [str(x) for x in ds.get("ImageType", [])]
        sd = _first_seq(ds, "SpecimenDescriptionSequence")
        ops = _first_seq(ds, "OpticalPathSequence")
        sfg = _first_seq(ds, "SharedFunctionalGroupsSequence")
        pms = _first_seq(sfg, "PixelMeasuresSequence") if sfg is not None else None
        ps = pms.get("PixelSpacing") if pms is not None else None
        if ps is None:
            ps = ds.get("PixelSpacing")
        ps = [float(v) for v in ps] if ps is not None else []
        mx, my, _ = mpp_from_header(ps, ds.get("ImagedVolumeWidth"), ds.get("ImagedVolumeHeight"),
                                    ds.get("TotalPixelMatrixColumns"), ds.get("TotalPixelMatrixRows"))
        ts = str(getattr(ds.file_meta, "TransferSyntaxUID", "") or "")
        row.update(
            patient_id=str(ds.get("PatientID", "") or ""), study_uid=str(ds.get("StudyInstanceUID", "") or ""),
            series_uid=str(ds.get("SeriesInstanceUID", "") or ""), sop_uid=str(ds.get("SOPInstanceUID", "") or ""),
            modality=str(ds.get("Modality", "") or ""), image_type="\\".join(it), role=classify_image_type(it),
            container_id=str(ds.get("ContainerIdentifier", "") or ""),
            specimen_id=str(sd.get("SpecimenIdentifier", "") or "") if sd is not None else "",
            rows=ds.get("Rows", ""), columns=ds.get("Columns", ""), tpm_columns=ds.get("TotalPixelMatrixColumns", ""),
            tpm_rows=ds.get("TotalPixelMatrixRows", ""), n_frames=ds.get("NumberOfFrames", ""),
            pixel_spacing_row_mm=ps[0] if len(ps) == 2 else "", pixel_spacing_col_mm=ps[1] if len(ps) == 2 else "",
            imaged_width_mm=ds.get("ImagedVolumeWidth", ""), imaged_height_mm=ds.get("ImagedVolumeHeight", ""),
            mpp_x="" if mx is None else round(mx, 6), mpp_y="" if my is None else round(my, 6),
            objective_power=(ops.get("ObjectiveLensPower", "") if ops is not None else ""),
            n_optical_paths=ds.get("NumberOfOpticalPaths", ""), transfer_syntax_uid=ts, codec=codec_of(ts),
        )
        for k in ("rows", "columns", "tpm_columns", "tpm_rows", "n_frames", "n_optical_paths", "objective_power",
                  "imaged_width_mm", "imaged_height_mm"):
            v = row[k]
            row[k] = "" if v in ("", None) else (round(float(v), 6) if k in ("imaged_width_mm", "imaged_height_mm", "objective_power") else int(v))
    except Exception as exc:  # noqa: BLE001 - corrupted header is data, not a crash
        row["error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    return row


def list_dicom_files(raw_root: Path, cohort_dir: str) -> list[Path]:
    """Sorted .dcm files under raw/<cohort>/<case>/<study>/SM_*/ (directory listing only)."""
    base = Path(raw_root) / cohort_dir
    out: list[Path] = []
    if not base.is_dir():
        return out
    for dirpath, _dirs, files in os.walk(base):
        out.extend(Path(dirpath) / f for f in files if f.endswith(".dcm"))
    return sorted(out)


def scan_cohort(raw_root: Path, cohort: str, threads: int = 16) -> list[dict[str, Any]]:
    _ds, raw_dir, _fam = COHORTS[cohort]
    files = list_dicom_files(raw_root, raw_dir)
    if threads > 1:
        with ThreadPoolExecutor(max_workers=min(threads, 16)) as ex:
            rows = list(ex.map(lambda p: read_instance_header(p, raw_root, cohort), files))
    else:
        rows = [read_instance_header(p, raw_root, cohort) for p in files]
    return sorted(rows, key=lambda r: r["rel_path"])


# --------------------------------------------------------------------------- series / slides
def build_series(instances: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group instances by SeriesInstanceUID (fallback: parent directory). One series == one slide pyramid."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in instances:
        key = r["series_uid"] or "dir:" + os.path.dirname(r["rel_path"])
        groups[key].append(r)
    out = []
    for key in sorted(groups):
        g = groups[key]
        ok = [r for r in g if not r["error"]]
        roles = Counter(r["role"] for r in ok)
        vols = [r for r in ok if r["role"] == "VOLUME"]
        base = max(vols, key=lambda r: (_num(r["tpm_columns"]) or 0, -len(r["rel_path"]), r["rel_path"])) if vols else None
        conts = {r["container_id"] for r in ok if r["container_id"]}
        row: dict[str, Any] = {c: "" for c in SERIES_COLUMNS}
        first = ok[0] if ok else g[0]
        row.update(
            cohort=first["cohort"], series_uid=first["series_uid"] or key, patient_id=first["patient_id"],
            study_uid=first["study_uid"], container_id=sorted(conts)[0] if conts else "",
            specimen_id=first["specimen_id"], series_dir=os.path.dirname(first["rel_path"]), n_instances=len(g),
            n_volume=roles.get("VOLUME", 0), n_thumbnail=roles.get("THUMBNAIL", 0), n_label=roles.get("LABEL", 0),
            n_overview=roles.get("OVERVIEW", 0), n_other=roles.get("OTHER", 0), is_tissue=base is not None,
            n_read_errors=len(g) - len(ok), container_consistent=len(conts) <= 1,
        )
        if base is not None:
            _mx, _my, st = mpp_from_header([base["pixel_spacing_row_mm"], base["pixel_spacing_col_mm"]]
                                           if base["pixel_spacing_row_mm"] != "" else [], base["imaged_width_mm"],
                                           base["imaged_height_mm"], base["tpm_columns"], base["tpm_rows"])
            it = base["image_type"].split("\\")
            row.update(
                base_rel_path=base["rel_path"], base_image_type=base["image_type"], width=base["tpm_columns"],
                height=base["tpm_rows"], mpp_x=base["mpp_x"], mpp_y=base["mpp_y"], mpp_status=st,
                objective_power=base["objective_power"], n_optical_paths=base["n_optical_paths"],
                transfer_syntax_uid=base["transfer_syntax_uid"], codec=base["codec"],
            )
            if "RESAMPLED" in it:  # largest VOLUME level is itself derived: no original-resolution level
                row["base_image_type"] = base["image_type"] + " (largest level is RESAMPLED)"
        else:
            row["mpp_status"] = "no_volume"
        out.append(row)
    return out


def build_slide_index(series: list[dict[str, Any]]) -> dict[str, Any]:
    """container id -> tissue series (list) / non-tissue-only ids."""
    tissue: dict[str, list[dict[str, Any]]] = defaultdict(list)
    nontissue: set[str] = set()
    for s in series:
        if s["is_tissue"] and s["container_id"]:
            tissue[s["container_id"]].append(s)
        elif s["container_id"]:
            nontissue.add(s["container_id"])
    nontissue -= set(tissue)
    return {"tissue": dict(tissue), "nontissue": nontissue}


# --------------------------------------------------------------------------- split mapping
def slide_status(slide_id: str, idx: dict[str, Any], composite_ids: set[str] | None = None) -> str:
    t = idx["tissue"].get(slide_id)
    if t:
        if len(t) > 1:
            return "ambiguous_multiple_series"
        return "matched" if t[0]["mpp_status"] == "ok" else "invalid_mpp"
    if slide_id in idx["nontissue"]:
        return "nontissue_only"
    return "unmatched"


def map_task(rows: list[dict[str, str]], idx: dict[str, Any], patient_of_series: dict[str, str] | None = None,
             composite_ids: set[str] | None = None) -> dict[str, Any]:
    """Exact-id mapping of one task split. A case is matched only when ALL its split slides are matched."""
    slides = sorted({r["slide_id"] for r in rows})
    status = {s: slide_status(s, idx) for s in slides}
    case_slides: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        case_slides[r["case_id"]].add(r["slide_id"])
    cases_ok = {c for c, ss in case_slides.items() if all(status[s] == "matched" for s in ss)}
    cases_any = {c for c, ss in case_slides.items() if any(status[s] == "matched" for s in ss)}
    pid_mismatch = []
    for s in slides:
        if status[s] == "matched":
            pid = idx["tissue"][s][0]["patient_id"]
            case = next(r["case_id"] for r in rows if r["slide_id"] == s)
            if pid != case:
                pid_mismatch.append(s)
    comp_hits = sorted(s for s in slides if status[s] == "unmatched" and composite_ids and s in composite_ids)
    return {
        "slides": slides, "slide_status": status, "n_split_slides": len(slides), "n_split_cases": len(case_slides),
        "cases_matched": sorted(cases_ok), "cases_any": sorted(cases_any),
        "cases_unmatched": sorted(set(case_slides) - cases_ok),
        "slides_matched": sum(v == "matched" for v in status.values()),
        "status_counts": dict(sorted(Counter(status.values()).items())),
        "case_id_ne_patient_id_slides": pid_mismatch, "composite_key_hits": comp_hits,
        "coverage": (len(cases_ok) / len(case_slides)) if case_slides else 0.0,
        "slide_coverage": (sum(v == "matched" for v in status.values()) / len(slides)) if slides else 0.0,
    }


def fold_coverage(rows: list[dict[str, str]], fold_cols: list[str], cases_ok: set[str]) -> list[dict[str, Any]]:
    out = []
    for fc in fold_cols:
        tr, te = set(), set()
        for r in rows:
            v = (r.get(fc) or "").strip().lower()
            if v == "train":
                tr.add(r["case_id"])
            elif v == "test":
                te.add(r["case_id"])
        out.append({
            "fold": fc, "train_cases": len(tr), "train_mapped": len(tr & cases_ok), "test_cases": len(te),
            "test_mapped": len(te & cases_ok),
            "train_coverage": (len(tr & cases_ok) / len(tr)) if tr else 0.0,
            "test_coverage": (len(te & cases_ok) / len(te)) if te else 0.0,
        })
    return out


def subset_rows(rows, cases_ok: set[str]):
    return [r for r in rows if r["case_id"] in cases_ok]


def eligibility(header, rows, task_col, task_type):
    """(label, reason, stats) with the frozen rule (reuses the panel-audit implementation)."""
    from src.wsi_pipeline.pathobench_panel_audit import analyze_split, eligibility_preview

    if not rows:
        return "excluded", "no_rows", {}
    stats = analyze_split(header, rows, task_col, task_type)
    label, reason = eligibility_preview(stats)
    return label, reason, stats


# --------------------------------------------------------------------------- decoder / decision
def probe_decoder_environment(sample_dicom: Path | None = None) -> dict[str, Any]:
    """Read-only availability check (find_spec + OpenSlide format detection on one header; no pixel decode)."""
    def has(m):
        try:
            return importlib.util.find_spec(m) is not None
        except (ImportError, ValueError):
            return False

    info = {m: has(m) for m in ("pydicom", "wsidicom", "openslide", "tiffslide", "pylibjpeg", "openjpeg", "imagecodecs",
                                "gdcm", "large_image", "trident")}
    try:
        from importlib.metadata import version

        info["openslide_python"] = version("openslide-python")
    except Exception:  # noqa: BLE001
        info["openslide_python"] = ""
    info["pydicom_pixel_decoder_for_jpeg2000"] = any(info[m] for m in ("pylibjpeg", "openjpeg", "imagecodecs", "gdcm"))
    info["pipeline_dicom_adapter"] = PIPELINE_HAS_DICOM_ADAPTER
    info["openslide_detect_format"] = ""
    if sample_dicom is not None and info["openslide"]:
        try:
            import openslide

            info["openslide_detect_format"] = str(openslide.OpenSlide.detect_format(str(sample_dicom)) or "")
        except Exception as exc:  # noqa: BLE001
            info["openslide_detect_format"] = f"error:{type(exc).__name__}"
    return info


def decoder_ok(env: dict[str, Any]) -> bool:
    """Extraction-capable only if the PIPELINE has a DICOM SM adapter (installed libs alone are not enough)."""
    return bool(env.get("pipeline_dicom_adapter"))


def decide_state(coverage: float, eligibility_label: str, decoder_supported: bool, *, mapped: int, split: int,
                 n_unresolved_slides: int, n_split_slides: int, status_counts: dict[str, int] | None = None):
    """Contract decision (thresholds frozen): returns (state, blocker)."""
    if coverage >= pr.MIN_COVERAGE:
        if eligibility_label == "excluded":
            return "excluded_by_protocol", f"frozen eligibility rule fails despite coverage {coverage:.3f}"
        if not decoder_supported:
            return "blocked_data", ("no DICOM SM decoder in the pipeline (coverage %d/%d = %.3f >= %.2f but no adapter "
                                    "reads DICOM series into tiles)" % (mapped, split, coverage, pr.MIN_COVERAGE))
        return "ready_for_gpu_extraction", ""
    sc = status_counts or {}
    detail = ", ".join(f"{k}={v}" for k, v in sorted(sc.items()) if k != "matched")
    return "blocked_data", ("mapped %d/%d = %.3f < %.2f; %d split slides resolve only to non-tissue or no series%s"
                            % (mapped, split, coverage, pr.MIN_COVERAGE, n_unresolved_slides,
                               f" ({detail})" if detail else ""))


# --------------------------------------------------------------------------- listings / hashes
def tree_listing_hash(raw_root: Path) -> tuple[str, int]:
    """sha256 over sorted (relpath,size,mtime_ns) of every file under raw_root (stat only)."""
    h = hashlib.sha256()
    n = 0
    entries = []
    for dirpath, _d, files in os.walk(raw_root):
        for f in files:
            p = os.path.join(dirpath, f)
            st = os.stat(p)
            entries.append((os.path.relpath(p, raw_root), st.st_size, st.st_mtime_ns))
    for e in sorted(entries):
        h.update(f"{e[0]}\t{e[1]}\t{e[2]}\n".encode())
        n += 1
    return h.hexdigest(), n


def write_csv_new(path: Path, rows: list[dict[str, Any]], columns) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(columns)
        for r in rows:
            w.writerow([r.get(c, "") for c in columns])


def read_split_tsv(path: Path):
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def parse_task_type(config_path: Path) -> str | None:
    try:
        for line in config_path.read_text().splitlines():
            if line.startswith("task_type:"):
                return line.split(":", 1)[1].strip()
    except OSError:
        return None
    return None
