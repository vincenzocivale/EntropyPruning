"""CPU-only readiness audit helpers for the DHMC LUAD PathoBench task (dhmc_luad/label, 5-class growth pattern).

Everything here is header/metadata level: zip listing + CRC-verified extraction, TIFF/OpenSlide header reads (no
pixel decoding), exact-id mapping to the official split, fold coverage, class counts, the frozen classification
eligibility rule, and the deterministic manifests. Never touches a GPU, never modifies or deletes an archive, never
overwrites an existing file.
"""
from __future__ import annotations

import csv
import hashlib
import math
import os
import zipfile
import zlib
from collections import Counter
from pathlib import Path

from src.wsi_pipeline import pathobench_readiness as pr

DATASET = "dhmc_luad"
TASK = "label"
CACHE_KEY = "dhmc_luad_v1"
CLASS_NAMES = {"0": "Acinar", "1": "Lepidic", "2": "Micropapillary", "3": "Papillary", "4": "Solid"}
MIN_MINORITY_TEST_CASES = 10  # frozen classification rule (unchanged): minority class < 10 unique test cases -> excluded
FOLD_COLS = tuple(f"fold_{i}" for i in range(5))
MPP_OK_RANGE = (0.2, 0.6)  # 20x-40x slides (0.25 / 0.5 um); anything else is 'nonstandard'
TARGET_MPP, PATCH = 0.5, 512
CONCH_DIM = 768

MANIFEST_COLUMNS = (
    "slide_id", "case_id", "raw_path", "format", "width", "height", "mpp_x", "mpp_y", "mpp_source", "n_levels",
    "tile_size", "size_bytes", "sha256", "crc32", "archive_part", "label", "class_name", *FOLD_COLS,
)
PLAN_COLUMNS = (
    "slide_id", "raw_path", "width", "height", "mpp_used", "tile_px_level0", "est_tiles_grid_upper_bound",
    "est_tiles_tissue_assumed", "est_full_conch_gb", "est_eaf_gb", "est_is_estimate", "wsi_arg_mpp_source",
)
CUSTOM_LIST_COLUMNS = ("wsi", "mpp")
TISSUE_FRACTION_ASSUMED = 0.4  # labelled assumption, only used for est_tiles_tissue_assumed


class DhmcError(RuntimeError):
    pass


# --------------------------------------------------------------------------- archives
def file_md5(path, chunk=1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_md5sums(path) -> dict:
    out = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            out[parts[-1].lstrip("*")] = parts[0].lower()
    return out


def stat_signature(paths) -> dict:
    return {str(p): (os.stat(p).st_size, os.stat(p).st_mtime_ns) for p in sorted(map(str, paths))}


def list_archive(zip_path) -> list:
    """Member inventory (no extraction). Raises on unsafe member names (nested paths / traversal)."""
    out = []
    with zipfile.ZipFile(zip_path) as zf:
        for i in zf.infolist():
            if i.is_dir():
                continue
            name = i.filename
            if "/" in name or "\\" in name or name.startswith(".") or name != os.path.basename(name):
                raise DhmcError(f"{zip_path}: unsafe or nested member name {name!r}")
            out.append({"member": name, "size": i.file_size, "compress_size": i.compress_size, "crc32": f"{i.CRC:08x}",
                        "archive": Path(zip_path).name})
    return out


def integrity_test(zip_path) -> str | None:
    """Full-read CRC test; returns the first bad member name or None."""
    with zipfile.ZipFile(zip_path) as zf:
        return zf.testzip()


def _crc_of_file(path, chunk=1 << 22) -> int:
    c = 0
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            c = zlib.crc32(b, c)
    return c & 0xFFFFFFFF


def extract_archive(zip_path, dest_dir) -> list:
    """Stream-extract every member into ``dest_dir`` with CRC32 verification and sha256 of the written bytes.

    Refuses to overwrite: an existing destination file is accepted only if it already has the exact size and CRC32
    of the member (verified resume, nothing rewritten); otherwise DhmcError. Members are written to ``*.part`` then
    atomically renamed; a CRC mismatch removes only the .part file this call created.
    """
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    recs = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            if name != os.path.basename(name) or name.startswith("."):
                raise DhmcError(f"unsafe member name {name!r}")
            target = dest / name
            part = dest / (name + ".part")
            if target.exists():
                if target.stat().st_size != info.file_size or _crc_of_file(target) != info.CRC:
                    raise DhmcError(f"refusing to overwrite existing {target} (size/CRC differ from archive member)")
                sha = pr.sha256_file(target)
                recs.append({"member": name, "path": target, "size": info.file_size, "crc32": f"{info.CRC:08x}", "sha256": sha,
                             "archive": Path(zip_path).name, "action": "verified_existing"})
                continue
            h, crc = hashlib.sha256(), 0
            try:
                with zf.open(info) as src, open(part, "xb") as out:
                    for b in iter(lambda: src.read(1 << 22), b""):
                        out.write(b)
                        h.update(b)
                        crc = zlib.crc32(b, crc)
                    out.flush()
                    os.fsync(out.fileno())
                if (crc & 0xFFFFFFFF) != info.CRC or os.path.getsize(part) != info.file_size:
                    raise DhmcError(f"CRC/size mismatch extracting {name} from {zip_path}")
                os.link(part, target)  # fails if target appeared meanwhile (no overwrite)
                os.unlink(part)
            except BaseException:
                if part.exists():
                    part.unlink()
                raise
            recs.append({"member": name, "path": target, "size": info.file_size, "crc32": f"{info.CRC:08x}", "sha256": h.hexdigest(),
                         "archive": Path(zip_path).name, "action": "extracted"})
    return recs


# --------------------------------------------------------------------------- headers
def classify_mpp(mpp_x, mpp_y) -> str:
    try:
        x, y = float(mpp_x), float(mpp_y)
    except (TypeError, ValueError):
        return "missing"
    if not (x > 0 and y > 0) or math.isnan(x) or math.isnan(y):
        return "missing"
    lo, hi = MPP_OK_RANGE
    if lo <= x <= hi and lo <= y <= hi and abs(x - y) / max(x, y) < 0.05:
        return "ok"
    return "nonstandard"


def read_header(path) -> dict:
    """Header-only read via tifffile (directory structure) and openslide (mpp, readability). No pixel decode."""
    out = {"format": "", "width": "", "height": "", "n_levels": "", "tile_size": "", "mpp_x": "", "mpp_y": "",
           "mpp_source": "", "openslide_readable": False, "openslide_vendor": "", "pyramidal": False, "error": ""}
    try:
        import tifffile

        with tifffile.TiffFile(str(path)) as tf:
            lv = tf.series[0].levels
            p0 = lv[0].pages[0]
            out["format"] = "bigtiff" if tf.is_bigtiff else "tiff"
            out["height"], out["width"] = int(p0.imagelength), int(p0.imagewidth)
            out["n_levels"] = len(lv)
            out["pyramidal"] = len(lv) > 1
            if p0.is_tiled:
                out["tile_size"] = f"{p0.tilewidth}x{p0.tilelength}"
            if "XResolution" in p0.tags and "YResolution" in p0.tags:
                unit = p0.tags["ResolutionUnit"].value if "ResolutionUnit" in p0.tags else None
                xr, yr = p0.tags["XResolution"].value, p0.tags["YResolution"].value
                to_um = {2: 25400.0, 3: 10000.0}.get(int(unit) if unit is not None else -1)
                if to_um and xr[0] and yr[0]:
                    out["mpp_x"], out["mpp_y"] = to_um * xr[1] / xr[0], to_um * yr[1] / yr[0]
                    out["mpp_source"] = "tiff_resolution_tags"
    except Exception as e:  # noqa: BLE001 - recorded, not hidden
        out["error"] = f"tifffile: {type(e).__name__}: {e}"
    try:
        import openslide

        s = openslide.OpenSlide(str(path))
        try:
            out["openslide_readable"] = True
            out["openslide_vendor"] = s.properties.get("openslide.vendor", "")
            if out["width"] == "":
                out["width"], out["height"] = s.dimensions
                out["n_levels"] = s.level_count
                out["pyramidal"] = s.level_count > 1
            mx, my = s.properties.get("openslide.mpp-x"), s.properties.get("openslide.mpp-y")
            if mx and my:
                out["mpp_x"], out["mpp_y"], out["mpp_source"] = float(mx), float(my), "openslide_properties"
        finally:
            s.close()
    except Exception as e:  # noqa: BLE001
        out["error"] = (out["error"] + " | " if out["error"] else "") + f"openslide: {type(e).__name__}: {e}"
    # implausible embedded resolution (DHMC tifs carry a placeholder 1000 um/px): reject, caller falls back to vendor metadata
    for k in ("mpp_x", "mpp_y"):
        if out[k] != "" and not (0.05 <= float(out[k]) <= 5.0):
            out["embedded_mpp_rejected"] = out[k]
            out["mpp_x"] = out["mpp_y"] = out["mpp_source"] = ""
            break
    return out


def read_metadata_csv(path) -> dict:
    """Vendor metadata (DHMC MetaData_Release_1.0.csv): file stem -> {class, mpp, mag, width, height, n_levels}."""
    out = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            name = (r.get("File Name") or "").strip()
            if not name:
                continue

            def num(k):
                try:
                    return float(r.get(k, ""))
                except (TypeError, ValueError):
                    return None
            out[Path(name).stem] = {"file_name": name, "class": (r.get("Class") or "").strip().lower(),
                                    "mpp": num("Microns Per Pixel"), "mag": num("Magnification"),
                                    "n_levels": num("The Number of Pyramid Levels in Tiff"),
                                    "width": num("Level[0] Image Width (Pixels)"), "height": num("Level[0] Image Height (Pixels)")}
    return out


# --------------------------------------------------------------------------- split / mapping / stats
def read_split(path) -> list:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    for c in ("case_id", "slide_id", "label", *FOLD_COLS):
        if rows and c not in rows[0]:
            raise DhmcError(f"split {path} lacks column {c}")
    return rows


def map_ids(split_slide_ids, raw_slide_ids) -> dict:
    """Exact-string id matching only (no case-folding, no fuzzy/prefix)."""
    raw = set(raw_slide_ids)
    split = list(split_slide_ids)
    dup = sorted(k for k, v in Counter(split).items() if v > 1)
    mapped = sorted(s for s in set(split) if s in raw)
    missing = sorted(s for s in set(split) if s not in raw)
    extra = sorted(raw - set(split))
    return {"mapped": mapped, "missing": missing, "raw_not_in_split": extra, "duplicate_split_slides": dup}


def class_counts(rows, mapped_slides=None) -> dict:
    """Unique-case counts per label (all rows, and restricted to mapped slides)."""
    sel = [r for r in rows if mapped_slides is None or r["slide_id"] in mapped_slides]
    pairs = {(r["case_id"], str(r["label"])) for r in sel}
    return dict(Counter(l for _, l in pairs))


def fold_coverage(rows, mapped_slides) -> list:
    out = []
    for fc in FOLD_COLS:
        rec = {"fold": fc}
        for role in ("train", "test"):
            sub = [r for r in rows if r[fc] == role]
            cases = {r["case_id"] for r in sub}
            got = {r["case_id"] for r in sub if r["slide_id"] in mapped_slides}
            rec[f"{role}_slides"] = len(sub)
            rec[f"{role}_cases"] = len(cases)
            rec[f"{role}_cases_mapped"] = len(got)
            rec[f"{role}_class_counts"] = dict(sorted(Counter(l for _, l in {(r["case_id"], str(r["label"])) for r in sub}).items()))
        out.append(rec)
    return out


def test_union_class_counts(rows, mapped_slides=None) -> dict:
    sel = [r for r in rows if any(r[fc] == "test" for fc in FOLD_COLS) and (mapped_slides is None or r["slide_id"] in mapped_slides)]
    return dict(sorted(Counter(l for _, l in {(r["case_id"], str(r["label"])) for r in sel}).items()))


def protocol_state(test_union_counts: dict, expected_classes=tuple(CLASS_NAMES), *, infra_ok: bool, coverage: float) -> tuple:
    """Frozen classification eligibility -> (readiness, blocker).

    Protocol exclusion takes precedence over infrastructure (the frozen rule is a property of the labels).
    Otherwise: no infra -> blocked_data; infra ok -> ready_for_gpu_extraction.
    """
    counts = {c: int(test_union_counts.get(c, 0)) for c in expected_classes}
    if len([c for c, v in counts.items() if v > 0]) < 2:
        return "excluded_by_protocol", "single class in test union (frozen rule, unchanged)"
    m = min(counts.values())
    small = sorted(c for c, v in counts.items() if v < MIN_MINORITY_TEST_CASES)
    if m < MIN_MINORITY_TEST_CASES:
        also = [f"{CLASS_NAMES.get(c, c)}={counts[c]}" for c in small]
        return "excluded_by_protocol", (f"minority class {m} < {MIN_MINORITY_TEST_CASES} unique test cases (frozen rule, unchanged); "
                                        f"classes below threshold: {', '.join(also)}")
    if not infra_ok or coverage < pr.MIN_COVERAGE:
        return "blocked_data", f"raw/mapping insufficient (coverage={coverage:.3f})"
    return "ready_for_gpu_extraction", ""


# --------------------------------------------------------------------------- estimates / plan
def est_tiles(width, height, mpp, target_mpp=TARGET_MPP, patch=PATCH) -> dict:
    """Grid-tile count at patch px / target_mpp from dimensions only (upper bound: ignores tissue mask)."""
    side = patch * target_mpp / float(mpp)  # level-0 pixels per tile
    n = math.ceil(int(width) / side) * math.ceil(int(height) / side)
    tissue = int(round(n * TISSUE_FRACTION_ASSUMED))
    return {"tile_px_level0": round(side, 2), "grid": n, "tissue": tissue,
            "full_gb": tissue * CONCH_DIM * 2 / 1e9, "eaf_gb": tissue * 0.15 * CONCH_DIM * 2 / 1e9}


def next_command(root_var="$EAF_WSI_ROOT") -> str:
    """Exact GPU-time sequence, flags mirroring scripts/runs/run_pathobench_core_precompute.sh (seg->coords->Full CONCH->Tile-EAF->TITAN)."""
    R = root_var
    wsi = f"{R}/datasets/downstream/wsi_level/{CACHE_KEY}/wsi_extracted"
    job = f"{R}/datasets/downstream/wsi_level/{CACHE_KEY}/artifacts/trident"
    lst = f"{R}/manifests/pathobench_readiness_v1/{DATASET}/dhmc_luad_custom_list_of_wsis.csv"
    run = "<RUN_DIR>"
    conch = f"{R}/caches/tile_eaf/{CACHE_KEY}/conch_v15"
    eaf = f"{R}/caches/tile_eaf/{CACHE_KEY}/conch_v15__pruned_src02_keep15"
    steps = [
        "# APPLIES ONLY IF the frozen protocol is amended (task is excluded_by_protocol). Needs a GPU; add a DATASETS entry "
        f"'{CACHE_KEY}|dhmc_luad|143|dhmc_luad_custom_list_of_wsis.csv' + a wsi_dir case to scripts/runs/run_pathobench_core_precompute.sh, or run:",
        f"PY=$CONDA_PREFIX/bin/python; TRIDENT=<TRIDENT_REPO>; NW=16",
        f"for ST in seg coords; do $PY scripts/features/wsi_preprocess.py --trident-repo $TRIDENT --wsi-dir {wsi} --job-dir {job} "
        f"--stages $ST --custom-list-of-wsis {lst} --segmenter grandqc --mag 20 --patch-size 512 --overlap 0 --max-workers $NW "
        "--clear-dead-locks --dead-lock-max-age-hours 1; done  # (empty-geodataframe slides: retry with --segmenter hest)",
        f"$PY scripts/runs/_precompute_helpers.py build-slides --manifest {lst} --wsi-dir {wsi} --out {run}/slides.csv",
        f"$PY scripts/runs/_precompute_helpers.py build-coords-registry --job-dir {job} --slides {run}/slides.csv --out {run}/coords_registry.csv --allow-missing ''",
        f"$PY scripts/eaf.py cache tile --data-root {R} --slides {run}/slides.csv --coords-registry {run}/coords_registry.csv --output-dir {conch} "
        f"--encoder conch_v15 --early-layer 2 --input-mag 20 --patch-size 512 --stride 512 --input-mpp 0.5 --storage-dtype float16 --dataset {CACHE_KEY} --num-workers 8",
        f"$PY scripts/eaf.py cache tile --data-root {R} --slides {run}/slides.csv --coords-registry {run}/coords_registry.csv --output-dir {eaf} "
        f"--pruned-adapter-ckpt {R}/checkpoints/frozen/conch15_titan/tile_eaf/src02_keep15/best.pt --prune-layer 2 --keep-ratio 0.15 --input-mag 20 "
        f"--patch-size 512 --stride 512 --input-mpp 0.5 --storage-dtype float16 --dataset {CACHE_KEY} --num-workers 8  # verify ckpt sha256 f5144983...b13b first",
        f"$PY scripts/features/cache_wsi_teacher.py --tile-cache-dir {conch} --output-dir {R}/caches/wsi_eaf/{CACHE_KEY}/titan --model titan "
        "--storage-dtype float16 --patch-size-level0 512",
    ]
    return "\n".join(steps)


# --------------------------------------------------------------------------- rows
def build_manifest_rows(split_rows, raw_files, headers, metadata, root, extract_recs) -> list:
    """One row per split slide that maps exactly to an extracted file; raw_path relative to ``root``."""
    by_id = {Path(p).stem: Path(p) for p in raw_files}
    rec_by = {r["member"]: r for r in extract_recs}
    rows = []
    for r in sorted(split_rows, key=lambda x: x["slide_id"]):
        p = by_id.get(r["slide_id"])
        if p is None:
            continue
        h = headers[r["slide_id"]]
        md = metadata.get(r["slide_id"], {})
        mx, my, src = h["mpp_x"], h["mpp_y"], h["mpp_source"]
        if src == "" and md.get("mpp"):
            mx = my = md["mpp"]
            src = "vendor_metadata_csv"
        rec = rec_by.get(p.name, {})
        rows.append({
            "slide_id": r["slide_id"], "case_id": r["case_id"], "raw_path": os.path.relpath(p, root), "format": h["format"],
            "width": h["width"], "height": h["height"], "mpp_x": _fmt(mx), "mpp_y": _fmt(my), "mpp_source": src,
            "n_levels": h["n_levels"], "tile_size": h["tile_size"], "size_bytes": os.path.getsize(p), "sha256": rec.get("sha256", ""),
            "crc32": rec.get("crc32", ""), "archive_part": rec.get("archive", ""), "label": r["label"],
            "class_name": CLASS_NAMES.get(str(r["label"]), ""), **{fc: r[fc] for fc in FOLD_COLS},
        })
    return rows


def _fmt(x):
    return "" if x in ("", None) else f"{float(x):.6g}"


def build_plan_rows(manifest_rows) -> list:
    out = []
    for m in manifest_rows:
        mpp = m["mpp_x"] or 0.5
        e = est_tiles(m["width"], m["height"], mpp)
        out.append({"slide_id": m["slide_id"], "raw_path": m["raw_path"], "width": m["width"], "height": m["height"], "mpp_used": mpp,
                    "tile_px_level0": e["tile_px_level0"], "est_tiles_grid_upper_bound": e["grid"],
                    "est_tiles_tissue_assumed": e["tissue"], "est_full_conch_gb": round(e["full_gb"], 4),
                    "est_eaf_gb": round(e["eaf_gb"], 4), "est_is_estimate": f"ESTIMATE (tissue fraction assumed {TISSUE_FRACTION_ASSUMED}; fp16 x{CONCH_DIM})",
                    "wsi_arg_mpp_source": m["mpp_source"]})
    return out


def build_custom_list_rows(manifest_rows, wsi_root_rel) -> list:
    """TRIDENT --custom-list-of-wsis rows: 'wsi' relative to wsi_extracted/, plus 'mpp' (needed if TIFF lacks mpp tags)."""
    return [{"wsi": os.path.relpath(m["raw_path"], wsi_root_rel), "mpp": m["mpp_x"]} for m in manifest_rows]
