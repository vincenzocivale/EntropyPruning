"""CPU-only readiness audit for the PathoBench task ``cptac_ccrcc_dhmc / OncoTreeCode`` (DHMC ccRCC + CPTAC-CCRCC).

Readiness only (not downstream usefulness). Everything here reads headers / central directories; nothing is
extracted, decoded, tiled or sent to a GPU, and the raw archives are never modified.

Key facts encoded by the rules below:
* DHMC ccRCC is distributed as flat PNG images inside zip archives: no pyramid, no MPP -> cannot enter the
  TRIDENT + CONCH 20x/0.5um recipe (which needs a pyramidal WSI with a valid MPP).
* CPTAC C3L/C3N slides are DICOM-SM (dual DICOM/TIFF) series; a split slide id maps to the ``ContainerIdentifier``
  of a VOLUME series. Only mapped series with a valid pixel spacing count as usable.
* The state is ``blocked_data`` unless usable coverage of the official split rows is >= MIN_COVERAGE.
"""
from __future__ import annotations

import csv
import hashlib
import struct
import zipfile
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np

from src.wsi_pipeline.pathobench_readiness import MIN_COVERAGE

PNG_SIG = b"\x89PNG\r\n\x1a\n"
FOLDS = ("fold_0", "fold_1", "fold_2", "fold_3", "fold_4")
WSI_EXT = (".svs", ".ndpi", ".mrxs", ".scn", ".tif", ".tiff", ".vms", ".vmu", ".bif", ".czi")
FLAT_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".gif")

MANIFEST_COLUMNS = (
    "slide_id", "case_id", "source_cohort", "mapped", "raw_path", "archive_member", "n_raw_files", "raw_bytes",
    "crc32", "format", "is_pyramidal_wsi", "width", "height", "mpp_um", "mpp_status", "usable_for_pipeline",
    "oncotree_code", "label_name") + FOLDS


# ------------------------------------------------------------------ split / cohorts
def source_cohort(slide_id: str) -> str:
    if slide_id.startswith("DHMC_"):
        return "DHMC"
    if slide_id.startswith(("C3L-", "C3N-")):
        return "CPTAC"
    return "UNKNOWN"


def read_split(path) -> list[dict]:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    for r in rows:
        r["source_cohort"] = source_cohort(r["slide_id"])
    return rows


def split_integrity(rows: list[dict]) -> dict:
    ids = [r["slide_id"] for r in rows]
    dup = sorted(k for k, v in Counter(ids).items() if v > 1)
    bad_fold = 0
    tests_per_row = Counter()
    for r in rows:
        roles = [r.get(f, "") for f in FOLDS]
        n_test = sum(x == "test" for x in roles)
        tests_per_row[n_test] += 1
        bad_fold += any(x not in ("train", "test", "") for x in roles)
    return {"n_rows": len(rows), "n_unique_slide_ids": len(set(ids)), "duplicate_slide_ids": dup,
            "n_unique_cases": len({r["case_id"] for r in rows}), "rows_by_n_test_folds": dict(sorted(tests_per_row.items())),
            "rows_with_unexpected_fold_role": bad_fold}


# ------------------------------------------------------------------ archives
def list_zip_members(zip_path) -> list[dict]:
    """Central-directory listing only (no decompression)."""
    out = []
    with zipfile.ZipFile(zip_path) as z:
        for i in z.infolist():
            if i.is_dir():
                continue
            out.append({"archive": Path(zip_path).name, "member": i.filename, "size": i.file_size,
                        "compress_size": i.compress_size, "crc32": f"{i.CRC:08x}"})
    return out


def md5_file(path, chunk=1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_md5sums(path) -> dict[str, str]:
    out = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            out[parts[-1].lstrip("*")] = parts[0].lower()
    return out


def verify_archives(archives: list, md5sums: dict, *, compute_md5=True, md5_fn=md5_file) -> list[dict]:
    """Per archive: is it a readable zip, listed md5 vs computed md5 (optional)."""
    res = []
    for a in sorted(Path(p) for p in archives):
        rec = {"archive": a.name, "bytes": a.stat().st_size, "zip_readable": False, "md5_expected": md5sums.get(a.name, ""),
               "md5_actual": "", "md5_ok": None}
        try:
            with zipfile.ZipFile(a) as z:
                rec["zip_readable"] = True
                rec["n_members"] = len([i for i in z.infolist() if not i.is_dir()])
        except zipfile.BadZipFile:
            rec["n_members"] = 0
        if compute_md5:
            rec["md5_actual"] = md5_fn(a)
            rec["md5_ok"] = bool(rec["md5_expected"]) and rec["md5_actual"] == rec["md5_expected"]
        res.append(rec)
    return res


def find_duplicates(members: list[dict]) -> dict:
    names = Counter(m["member"] for m in members)
    crcs = Counter((m["crc32"], m["size"]) for m in members)
    return {"duplicate_member_names": sorted(k for k, v in names.items() if v > 1),
            "n_duplicate_content_groups": sum(v > 1 for v in crcs.values())}


# ------------------------------------------------------------------ format classification
def png_info(head: bytes) -> dict:
    """Parse IHDR (+ pHYs if it appears before the first IDAT) from the first bytes of a PNG."""
    if not head.startswith(PNG_SIG):
        raise ValueError("not a PNG")
    pos = 8
    info = {"width": None, "height": None, "phys": None}
    while pos + 8 <= len(head):
        ln, typ = struct.unpack(">I4s", head[pos:pos + 8])
        body = head[pos + 8:pos + 8 + ln]
        if typ == b"IHDR" and len(body) >= 13:
            info["width"], info["height"] = struct.unpack(">II", body[:8])
            info["bit_depth"], info["color_type"] = body[8], body[9]
        elif typ == b"pHYs" and len(body) >= 9:
            x, y, unit = struct.unpack(">IIB", body[:9])
            info["phys"] = {"x": x, "y": y, "unit": unit}
        elif typ == b"IDAT":
            break
        pos += 12 + ln
    return info


def classify_format(name: str, head: bytes) -> dict:
    """Format class from name + first bytes. Only real pyramid-capable WSI containers can be 'pyramidal_wsi_candidate'."""
    low = name.lower()
    if head.startswith(PNG_SIG) or low.endswith(FLAT_EXT):
        return {"format": "png" if head.startswith(PNG_SIG) or low.endswith(".png") else "flat_image", "is_pyramidal_wsi": False}
    if len(head) >= 132 and head[128:132] == b"DICM":
        return {"format": "dicom_sm", "is_pyramidal_wsi": True}
    if low.endswith(WSI_EXT) or head[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
        return {"format": "wsi_tiff_like", "is_pyramidal_wsi": True}
    return {"format": "unknown", "is_pyramidal_wsi": False}


def png_mpp_status(info: dict) -> tuple[float | None, str]:
    """A PNG never carries a trustworthy MPP. pHYs (if any) is only a pixel density of unknown physical meaning."""
    phys = info.get("phys")
    if phys and phys.get("unit") == 1 and phys.get("x"):
        return None, "png_phys_unverified"
    return None, "missing"


def read_png_headers(zip_path, members: list[str], nbytes=4096) -> dict[str, dict]:
    out = {}
    with zipfile.ZipFile(zip_path) as z:
        for m in members:
            with z.open(m) as fh:
                head = fh.read(nbytes)
            fmt = classify_format(m, head)
            rec = dict(fmt)
            if fmt["format"] == "png":
                info = png_info(head)
                rec.update(width=info["width"], height=info["height"])
                rec["mpp_um"], rec["mpp_status"] = png_mpp_status(info)
            else:
                rec.update(width=None, height=None, mpp_um=None, mpp_status="missing")
            out[m] = rec
    return out


# ------------------------------------------------------------------ minimal DICOM header reader (no pydicom)
_LONG_VR = {b"OB", b"OD", b"OF", b"OL", b"OV", b"OW", b"SQ", b"UC", b"UN", b"UR", b"UT"}
_WANTED = {
    (0x0002, 0x0010): ("TransferSyntax", "UI"), (0x0008, 0x0008): ("ImageType", "CS"),
    (0x0040, 0x0512): ("ContainerIdentifier", "SH"), (0x0028, 0x0010): ("Rows", "US"), (0x0028, 0x0011): ("Columns", "US"),
    (0x0048, 0x0006): ("TotalPixelMatrixColumns", "UL"), (0x0048, 0x0007): ("TotalPixelMatrixRows", "UL"),
    (0x0028, 0x0030): ("PixelSpacing", "DS"),
}


class _Stop(Exception):
    pass


def _decode(vr, val):
    if vr == "US":
        return struct.unpack("<H", val[:2])[0] if len(val) >= 2 else None
    if vr == "UL":
        return struct.unpack("<I", val[:4])[0] if len(val) >= 4 else None
    return val.decode("latin-1").strip(" \x00")


def _walk(buf, pos, end, out, depth, in_undefined_item=False):
    end = min(end, len(buf))
    while pos + 8 <= end:
        g, e = struct.unpack_from("<HH", buf, pos)
        if g == 0xFFFE:
            ln = struct.unpack_from("<I", buf, pos + 4)[0]
            if e == 0xE00D:  # item delimiter
                return pos + 8
            if e == 0xE0DD:  # sequence delimiter
                return pos + 8
            if e == 0xE000:  # item
                if ln == 0xFFFFFFFF:
                    pos = _walk(buf, pos + 8, end, out, depth + 1, True)
                else:
                    _walk(buf, pos + 8, min(pos + 8 + ln, end), out, depth + 1)
                    pos += 8 + ln
                continue
            raise _Stop()
        if depth == 0 and ((g, e) == (0x7FE0, 0x0010) or (g, e) == (0x5200, 0x9230)):
            raise _Stop()
        vr = bytes(buf[pos + 4:pos + 6])
        if vr in _LONG_VR:
            if pos + 12 > len(buf):
                raise _Stop()
            ln = struct.unpack_from("<I", buf, pos + 8)[0]
            hdr = 12
        else:
            ln = struct.unpack_from("<H", buf, pos + 6)[0]
            hdr = 8
        body = pos + hdr
        if vr == b"SQ":
            if ln == 0xFFFFFFFF:
                pos = _walk(buf, body, end, out, depth + 1)
            else:
                _walk(buf, body, min(body + ln, end), out, depth + 1)
                pos = body + ln
            continue
        if (g, e) == (0x7FE0, 0x0010):
            raise _Stop()
        if body + ln > len(buf):
            raise _Stop()  # truncated read budget
        key = _WANTED.get((g, e))
        if key and key[0] not in out:
            out[key[0]] = _decode(key[1], bytes(buf[body:body + ln]))
        pos = body + ln
    return pos


def parse_dicom_header(buf: bytes) -> dict:
    """Return the selected header fields of an explicit-VR-little-endian DICOM buffer (first bytes of the file)."""
    if len(buf) < 132 or buf[128:132] != b"DICM":
        raise ValueError("no DICM preamble")
    out: dict = {}
    try:
        _walk(buf, 132, len(buf), out, 0)
    except (_Stop, struct.error):
        pass
    return out


def mpp_from_pixel_spacing(ps) -> float | None:
    """DICOM PixelSpacing is in mm/pixel ('row\\col'); returns um/pixel or None when absent/invalid."""
    if not ps:
        return None
    try:
        vals = [float(x) for x in str(ps).split("\\")]
    except ValueError:
        return None
    if not vals or any(v <= 0 for v in vals):
        return None
    return round(1000.0 * vals[0], 6)


def _read_header(f, budgets=(1 << 20, 16 << 20)) -> dict:
    h: dict = {}
    for b in budgets:
        with open(f, "rb") as fh:
            h = parse_dicom_header(fh.read(b))
        if "ContainerIdentifier" in h and "PixelSpacing" in h:
            break
        if f.stat().st_size <= b:
            break
    return h


def probe_dicom_series(series_dir) -> dict:
    """Headers of every .dcm in one series dir (no pixel reads). Base level = the file with the widest matrix."""
    series_dir = Path(series_dir)
    files = sorted(series_dir.glob("*.dcm"))
    best, image_type, container, n_ok, total_bytes = None, "", "", 0, 0
    for f in files:
        total_bytes += f.stat().st_size
        try:
            h = _read_header(f)
        except (OSError, ValueError):
            continue
        n_ok += 1
        image_type = image_type or h.get("ImageType", "")
        container = container or h.get("ContainerIdentifier", "")
        w = h.get("TotalPixelMatrixColumns") or 0
        if best is None or w > (best.get("TotalPixelMatrixColumns") or 0):
            best = h
    best = best or {}
    return {"series": series_dir.name, "n_files": len(files), "n_headers_ok": n_ok, "bytes": total_bytes,
            "image_type": image_type, "is_volume": "VOLUME" in image_type.split("\\"),
            "container_id": container, "width": best.get("TotalPixelMatrixColumns"), "height": best.get("TotalPixelMatrixRows"),
            "mpp_um": mpp_from_pixel_spacing(best.get("PixelSpacing")), "transfer_syntax": best.get("TransferSyntax", "")}


# ------------------------------------------------------------------ statistics
def crosstab(pairs) -> tuple[list, list, np.ndarray]:
    rows = sorted({a for a, _ in pairs}, key=str)
    cols = sorted({b for _, b in pairs}, key=str)
    t = np.zeros((len(rows), len(cols)), dtype=float)
    for a, b in pairs:
        t[rows.index(a), cols.index(b)] += 1
    return rows, cols, t


def cramers_v(table) -> dict:
    """Cramer's V (plain and Bergsma bias-corrected) of a contingency table; degenerate tables give V=nan."""
    t = np.asarray(table, dtype=float)
    n = t.sum()
    r, c = t.shape
    if n == 0 or r < 2 or c < 2:
        return {"chi2": float("nan"), "dof": 0, "n": float(n), "v": float("nan"), "v_bias_corrected": float("nan")}
    exp = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / n
    mask = exp > 0
    chi2 = float((((t - exp) ** 2)[mask] / exp[mask]).sum())
    k = min(r - 1, c - 1)
    v = float(np.sqrt(chi2 / (n * k)))
    phi2c = max(0.0, chi2 / n - (r - 1) * (c - 1) / (n - 1)) if n > 1 else 0.0
    rc = r - (r - 1) ** 2 / (n - 1) if n > 1 else r
    cc = c - (c - 1) ** 2 / (n - 1) if n > 1 else c
    denom = min(rc - 1, cc - 1)
    vc = float(np.sqrt(phi2c / denom)) if denom > 0 else float("nan")
    return {"chi2": chi2, "dof": (r - 1) * (c - 1), "n": float(n), "v": v, "v_bias_corrected": vc}


def coverage_by(rows: list[dict], flag: str, key=None) -> dict:
    """{group: {n, n_flag, coverage}} with flag a key of the row dicts (truthy = covered)."""
    acc: dict = {}
    for r in rows:
        g = key(r) if key else "all"
        a = acc.setdefault(g, [0, 0])
        a[0] += 1
        a[1] += bool(r.get(flag))
    return {g: {"n": n, "n_covered": k, "coverage": (k / n if n else 0.0)} for g, (n, k) in sorted(acc.items(), key=lambda x: str(x[0]))}


def decide_state(n_rows: int, n_usable: int, min_coverage: float = MIN_COVERAGE) -> tuple[str, float]:
    """blocked_data unless usable (mapped + pyramidal WSI + valid MPP) coverage of split rows >= min_coverage."""
    cov = (n_usable / n_rows) if n_rows else 0.0
    return ("ready_for_gpu_extraction" if cov >= min_coverage else "blocked_data"), cov


# ------------------------------------------------------------------ manifest
def build_manifest_rows(split_rows, label_names, dhmc_members, cptac_series, *, rel=lambda p: str(p)) -> list[dict]:
    """One row per official split row (mapped=false rows kept explicit).

    dhmc_members: {slide_id: {member, archive_rel, size, crc32, format, is_pyramidal_wsi, width, height, mpp_um, mpp_status}}
    cptac_series: {slide_id: probe dict (+ 'path' series dir)} for VOLUME series only.
    """
    out = []
    for r in split_rows:
        sid, coh = r["slide_id"], r["source_cohort"]
        row = {c: "" for c in MANIFEST_COLUMNS}
        row.update(slide_id=sid, case_id=r["case_id"], source_cohort=coh, mapped="false", format="", is_pyramidal_wsi="false",
                   mpp_status="missing", usable_for_pipeline="false", oncotree_code=r["OncoTreeCode"],
                   label_name=label_names.get(int(r["OncoTreeCode"]), ""))
        for f in FOLDS:
            row[f] = r[f]
        if coh == "DHMC" and sid in dhmc_members:
            m = dhmc_members[sid]
            row.update(mapped="true", raw_path=m["archive_rel"], archive_member=m["member"], n_raw_files=1, raw_bytes=m["size"],
                       crc32=m["crc32"], format=m["format"], is_pyramidal_wsi=str(bool(m["is_pyramidal_wsi"])).lower(),
                       width=m["width"] or "", height=m["height"] or "", mpp_um=m["mpp_um"] or "", mpp_status=m["mpp_status"])
        elif coh == "CPTAC" and sid in cptac_series:
            s = cptac_series[sid]
            ok = s["mpp_um"] is not None
            row.update(mapped="true", raw_path=rel(s["path"]), n_raw_files=s["n_files"], raw_bytes=s["bytes"], format="dicom_sm",
                       is_pyramidal_wsi="true", width=s["width"] or "", height=s["height"] or "", mpp_um=s["mpp_um"] or "",
                       mpp_status="dicom_pixel_spacing" if ok else "missing")
        row["usable_for_pipeline"] = str(row["mapped"] == "true" and row["is_pyramidal_wsi"] == "true" and row["mpp_status"] not in
                                         ("missing", "png_phys_unverified")).lower()
        out.append(row)
    return out


def summarise_manifest(rows: list[dict]) -> dict:
    flat = [{**r, "mapped": r["mapped"] == "true", "usable": r["usable_for_pipeline"] == "true"} for r in rows]
    return {
        "n_rows": len(flat),
        "mapped_by_cohort": coverage_by(flat, "mapped", key=lambda r: r["source_cohort"]),
        "usable_by_cohort": coverage_by(flat, "usable", key=lambda r: r["source_cohort"]),
        "mapped_by_fold_test": {f: coverage_by([r for r in flat if r[f] == "test"], "mapped", key=lambda r: r["source_cohort"]) for f in FOLDS},
        "mapped_by_fold_train": {f: coverage_by([r for r in flat if r[f] == "train"], "mapped", key=lambda r: r["source_cohort"]) for f in FOLDS},
        "usable_by_fold_test": {f: coverage_by([r for r in flat if r[f] == "test"], "usable").get("all", {"n": 0, "n_covered": 0, "coverage": 0.0}) for f in FOLDS},
        "n_mapped": sum(r["mapped"] for r in flat), "n_usable": sum(r["usable"] for r in flat),
    }


def class_distribution(split_rows: list[dict], label_names: dict) -> dict:
    """Class counts (slides and unique cases) overall and per source cohort + confounding statistics."""
    out = {"slides": {}, "cases": {}}
    for unit in ("slides", "cases"):
        seen, pairs = set(), []
        for r in split_rows:
            k = (r["case_id"], r["OncoTreeCode"], r["source_cohort"]) if unit == "cases" else (r["slide_id"], r["OncoTreeCode"], r["source_cohort"])
            if k in seen:
                continue
            seen.add(k)
            pairs.append((int(r["OncoTreeCode"]), r["source_cohort"]))
        classes, cohorts, t = crosstab(pairs)
        out[unit] = {"classes": [label_names.get(c, str(c)) for c in classes], "class_codes": classes, "cohorts": cohorts,
                     "table": t.astype(int).tolist(), "cramers_v": cramers_v(t)}
        dh = [p for p in pairs if p[1] == "DHMC"]
        out[unit]["DHMC_only_class_counts"] = dict(sorted(Counter(p[0] for p in dh).items()))
    return out
