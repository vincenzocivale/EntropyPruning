"""SURGEN (SR386) readiness under the shared PathoBench readiness contract (CPU-only, metadata-only helpers).

Pure functions used by ``scripts/evaluation/prepare_surgen_readiness.py``. Nothing here opens a slide pixel,
touches a GPU or writes outside the directories handed in by the caller. Slide metadata is supplied as dicts
(the output of :func:`src.wsi_pipeline.czi_reader.read_czi_metadata` or an error record), so everything is
testable with synthetic data.

Decisions encoded here
  * slide <-> split join is on the EXACT ``slide_id``; the split ``case_id`` lost its leading zeros for ids < 100
    (slide ids keep three digits), so it is only used as a cross-check on the INTEGER value. A mismatch or a
    duplicated raw stem is reported as ambiguous and never forced.
  * an unreadable slide (truncated download) is excluded from the canonical manifest; its split case counts as
    "not mapped": coverage = mapped_cases / split_cases, and a task is ``ready_for_gpu_extraction`` only if
    coverage >= MIN_COVERAGE and no blocker remains.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import sys
from pathlib import Path

from src.wsi_pipeline.pathobench_readiness import MIN_COVERAGE

DATASET = "surgen_sr386"
CACHE_KEY = "surgen_v1"
SLIDE_RE = re.compile(r"^SR386_40X_HE_T(\d+)_(\d+)$")
STATUS_OS = "survival_uncensored_selected_on_event"
TARGET_MPP, PATCH_SIZE = 0.5, 512
DEFAULT_TISSUE_FRACTION = 0.4
DEFAULT_BYTES_PER_TILE = 3112.5  # previous SURGEN audit rate (BRACS conch_v15 npyd, embeddings+coords+attention)
# Measured on caches/tile_eaf/bracs_v1 + caches/wsi_eaf/bracs_v1 (2026-09-30): 1434 MB Full-TITAN / 2.0 M tiles,
# 966 MB TRIDENT artifacts / 547 slides. Used ONLY for the labelled disk estimate.
TITAN_BYTES_PER_TILE = 717.0
TRIDENT_BYTES_PER_SLIDE = 1.77e6
SUBSETS = {  # relative to $EAF_WSI_ROOT
    "raw_dir": "datasets/downstream/wsi_level/surgen_v1/wsi/SR386_WSIs",
    "labels": "datasets/downstream/wsi_level/surgen_v1/wsi/SR386_labels.csv",
    "splits": "datasets/downstream/wsi_level/pathobench_v1/splits/sr386_",
}
TASKS = {
    "braf_mutant_binary": ("pathobench_surgen_braf", "binary_classification"),
    "mmr_loss_binary": ("pathobench_surgen_mmr", "binary_classification"),
    "ras_mutant_binary": ("pathobench_surgen_ras", "binary_classification"),
    "died_within_5_years": ("pathobench_surgen_died_within_5_years", "binary_classification"),
    "OS": ("pathobench_surgen_os", "survival"),
}
# Official source of the raw CZI files (BioStudies/BioImage Archive S-BIAD1285 "Files/SR386_WSIs"); sizes from an
# HTTP HEAD request on 2026-09-30 (no bytes downloaded). Local copies are truncated (directory offset beyond EOF).
OFFICIAL_BASE_URL = "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/285/S-BIAD1285/Files/SR386_WSIs"
OFFICIAL_SIZES = {
    "SR386_40X_HE_T072_01": 6761286240, "SR386_40X_HE_T075_01": 5114845472,
    "SR386_40X_HE_T079_01": 3816486720, "SR386_40X_HE_T091_01": 5694397792,
}
MANIFEST_COLUMNS = ("slide_id", "case_id", "raw_path", "format", "width", "height", "mpp_x", "mpp_y", "n_levels",
                    "pixel_type", "size_bytes", "readable", "in_tasks")
PLAN_COLUMNS = ("slide_id", "est_tiles", "est_gb", "downsample_to_20x", "pyramid_level_used", "resize_factor",
                "is_estimate", "notes")
TASK_MANIFEST_COLUMNS = ("slide_id", "case_id", "raw_path", "task", "label", "os_days", "os_event")
EXCLUDED_COLUMNS = ("slide_id", "case_id", "raw_path", "size_bytes_local", "size_bytes_official", "excluded_reason",
                    "error", "tasks_affected")
VERIFICATION_COLUMNS = ("slide_id", "raw_path", "open_ok", "readable", "excluded_reason", "blockers", "error", "width", "height",
                        "mpp_x", "mpp_y", "n_levels", "level_downsamples", "pixel_type", "n_scenes", "size_bytes")
TRIDENT_LIST_COLUMNS = ("wsi",)


# ------------------------------------------------------------------------------------------- ids


def case_from_slide_id(slide_id: str) -> str | None:
    m = SLIDE_RE.match(slide_id)
    return m.group(1) if m else None


def padded_case(slide_id: str) -> str:
    c = case_from_slide_id(slide_id)
    return c.zfill(3) if c else ""


def rel_to_root(path, root) -> str:
    """Path relative to $EAF_WSI_ROOT (never absolute)."""
    return Path(os.path.relpath(str(path), str(root))).as_posix()


# ------------------------------------------------------------------------------------- slide status


def classify_slide(meta: dict) -> dict:
    """{readable, excluded_reason, blockers} from a czi metadata dict (or an error record)."""
    if not meta.get("open_ok"):
        found = re.search(r"offset (\d+)", str(meta.get("error", "")))
        size = meta.get("file_size_bytes")
        if found and size is not None and int(found.group(1)) > int(size):
            return {"readable": False, "excluded_reason": "truncated_download",
                    "blockers": ["cannot_open", "truncated_file_suspected"]}
        return {"readable": False, "excluded_reason": "cannot_open", "blockers": ["cannot_open"]}
    b = []
    if meta.get("mpp") is None:
        b.append("missing_mpp")
    if any(str(w).startswith("implausible_mpp") for w in meta.get("warnings", [])):
        b.append("implausible_mpp")
    if meta.get("is_multi_scene"):
        b.append("multi_scene")
    if not meta.get("is_rgb_like"):
        b.append("non_rgb_pixel_type")
    if meta.get("mpp_isotropic") is False:
        b.append("anisotropic_mpp")
    # readable = the file opens and its metadata parses; blockers only matter for slides a task NEEDS
    # (see ``apply_blockers_to_needed``): e.g. a multi-scene slide that no split uses stays readable.
    return {"readable": True, "excluded_reason": "", "blockers": b}


def apply_blockers_to_needed(verif: list[dict], blockers: dict[str, list[str]], needed: set[str]) -> None:
    """Mark a readable slide that a split needs AND that has extraction blockers as excluded (in place)."""
    for v in verif:
        b = blockers.get(v["slide_id"], [])
        if v["readable"] and b and v["slide_id"] in needed:
            v["readable"], v["excluded_reason"] = False, "unusable:" + ",".join(b)


def verification_row(slide_id: str, raw_path_rel: str, meta: dict) -> dict:
    c = classify_slide(meta)
    ok = bool(meta.get("open_ok"))
    return {
        "slide_id": slide_id, "raw_path": raw_path_rel, "open_ok": ok, "readable": c["readable"],
        "excluded_reason": c["excluded_reason"], "blockers": ";".join(c["blockers"]), "error": "" if ok else str(meta.get("error", ""))[:300],
        "width": meta.get("width") if ok else "", "height": meta.get("height") if ok else "",
        "mpp_x": meta.get("mpp_x") if ok else "", "mpp_y": meta.get("mpp_y") if ok else "",
        "n_levels": meta.get("n_levels") if ok else "",
        "level_downsamples": ",".join(f"{float(d):g}" for d in meta.get("level_downsamples") or []) if ok else "",
        "pixel_type": ";".join(meta.get("pixel_types") or []) if ok else "",
        "n_scenes": meta.get("n_scenes") if ok else "", "size_bytes": meta.get("file_size_bytes", ""),
    }


# ---------------------------------------------------------------------------------------- mapping


def map_task(split_rows: list[dict], slides: dict[str, dict]) -> dict:
    """Exact-slide-id mapping of one split to the raw slides.

    ``slides``: slide_id -> {"readable": bool, "n_files": int}. Returns readable/unreadable/missing/ambiguous slide
    ids and the case-level counts. A split row whose integer case_id disagrees with its slide id is ``ambiguous``.
    """
    unique: dict[str, dict] = {}
    for r in split_rows:
        unique.setdefault(r["slide_id"], r)
    readable, unreadable, missing, ambiguous = [], [], [], []
    for sid, r in unique.items():
        info = slides.get(sid)
        c = case_from_slide_id(sid)
        if info is None:
            missing.append(sid)
        elif info.get("n_files", 1) != 1 or c is None or int(c) != int(r["case_id"]):
            ambiguous.append(sid)
        elif info["readable"]:
            readable.append(sid)
        else:
            unreadable.append(sid)
    cases = {int(r["case_id"]) for r in split_rows}
    bad_cases = set()
    for sid, r in unique.items():
        if sid not in readable:
            bad_cases.add(int(r["case_id"]))
    # a case is mapped only if every split slide of that case is mapped and readable
    mapped_cases = cases - bad_cases
    return {
        "n_rows": len(split_rows), "n_split_slides": len(unique), "split_cases": len(cases),
        "mapped_readable": sorted(readable), "unreadable": sorted(unreadable), "missing_raw": sorted(missing),
        "ambiguous": sorted(ambiguous), "mapped_cases": len(mapped_cases),
        "coverage": (len(mapped_cases) / len(cases)) if cases else 0.0,
        "case_id_leading_zero_stripped_rows": sum(len(str(r["case_id"])) != 3 for r in split_rows),
    }


def fold_columns(rows: list[dict]) -> list[str]:
    cols = list(rows[0].keys()) if rows else []
    return sorted([c for c in cols if re.fullmatch(r"fold_\d+", c)], key=lambda c: int(c.split("_")[1]))


def fold_summary(rows: list[dict]) -> dict:
    per_fold = []
    tested: dict[str, int] = {r["case_id"]: 0 for r in rows}
    for c in fold_columns(rows):
        te = [r["case_id"] for r in rows if r[c] == "test"]
        for cid in set(te):
            tested[cid] += 1
        per_fold.append({"fold": c, "n_train": sum(r[c] == "train" for r in rows), "n_test": len(te)})
    return {"per_fold": per_fold, "each_case_tested_exactly_once": bool(per_fold) and all(n == 1 for n in tested.values())}


def task_counts(task: str, ttype: str, rows: list[dict]) -> dict:
    if ttype == "survival":
        ev = [float(r["OS_event"]) for r in rows]
        return {"events": int(sum(e == 1 for e in ev)), "censored": int(sum(e == 0 for e in ev)),
                "n": len(ev), "uncensored": bool(ev) and all(e == 1 for e in ev)}
    out: dict = {}
    for r in rows:
        out[str(r[task])] = out.get(str(r[task]), 0) + 1
    return dict(sorted(out.items()))


def summarize_folds(fs: dict) -> str:
    ntr = [f["n_train"] for f in fs["per_fold"]]
    nte = [f["n_test"] for f in fs["per_fold"]]
    if not ntr:
        return "no split"
    return f"train {min(ntr)}-{max(ntr)} / test {min(nte)}-{max(nte)} per fold ({len(ntr)} folds)"


# ---------------------------------------------------------------------------------------- manifests


def build_manifest_rows(slides: list[dict], slide_tasks: dict[str, list[str]]) -> list[dict]:
    """Canonical manifest rows for READABLE slides only. ``slides``: verification rows + metadata (see script)."""
    rows = []
    for s in slides:
        if not s["readable"]:
            continue
        rows.append({
            "slide_id": s["slide_id"], "case_id": padded_case(s["slide_id"]), "raw_path": s["raw_path"], "format": "czi",
            "width": s["width"], "height": s["height"], "mpp_x": s["mpp_x"], "mpp_y": s["mpp_y"],
            "n_levels": s["n_levels"], "pixel_type": s["pixel_type"], "size_bytes": s["size_bytes"], "readable": "true",
            "in_tasks": ";".join(sorted(slide_tasks.get(s["slide_id"], []))),
        })
    return rows


def build_plan_rows(slides: list[dict], bytes_per_tile: float, tissue_fraction: float = DEFAULT_TISSUE_FRACTION,
                    needed: set[str] | None = None) -> list[dict]:
    """Dry-run of the future extraction from dimensions only (ESTIMATES): 512 px @ 0.5 um/px (20x), stride 512."""
    from src.wsi_pipeline import czi_reader as cr

    rows = []
    for s in slides:
        if not s["readable"]:
            continue
        p = cr.plan_tiles(int(s["width"]), int(s["height"]), float(s["mpp_x"]), TARGET_MPP, PATCH_SIZE, tissue_fraction)
        ds, lvl = p["downsample_to_target"], p["pyramid_level_for_target"]
        n_levels = int(s["n_levels"])
        resize = ds / (2 ** lvl)
        note = (f"ESTIMATE from dimensions only: grid_tiles={p['grid_tiles']} x assumed tissue fraction {tissue_fraction}; "
                f"read pyramid level {lvl} (2^{lvl}) then resize x{resize:.3f} to 0.5 um/px")
        if lvl >= n_levels:
            note += f"; WARNING level {lvl} missing (n_levels={n_levels})"
        if s.get("blockers"):
            note += f"; extraction blockers (slide not used by any task): {s['blockers']}"
        if needed is not None and s["slide_id"] not in needed:
            note += "; slide is not needed by any of the 5 tasks"
        rows.append({
            "slide_id": s["slide_id"], "est_tiles": p["est_tiles"], "est_gb": round(p["est_tiles"] * bytes_per_tile / 1e9, 4),
            "downsample_to_20x": round(ds, 4), "pyramid_level_used": lvl, "resize_factor": round(resize, 4),
            "is_estimate": "true", "notes": note,
        })
    return rows


def build_task_manifest_rows(task: str, split_rows: list[dict], readable: set[str], raw_paths: dict[str, str]) -> list[dict]:
    rows, seen = [], set()
    for r in split_rows:
        sid = r["slide_id"]
        if sid not in readable or sid in seen:
            continue
        seen.add(sid)
        rows.append({
            "slide_id": sid, "case_id": padded_case(sid), "raw_path": raw_paths[sid], "task": task,
            "label": r[task], "os_days": r.get("OS_days", "") if task == "OS" else "",
            "os_event": r.get("OS_event", "") if task == "OS" else "",
        })
    return rows


def build_excluded_rows(verif: list[dict], slide_tasks: dict[str, list[str]]) -> list[dict]:
    rows = []
    for v in verif:
        if v["readable"]:
            continue
        rows.append({
            "slide_id": v["slide_id"], "case_id": padded_case(v["slide_id"]), "raw_path": v["raw_path"],
            "size_bytes_local": v["size_bytes"], "size_bytes_official": OFFICIAL_SIZES.get(v["slide_id"], ""),
            "excluded_reason": v["excluded_reason"], "error": v["error"],
            "tasks_affected": ";".join(sorted(slide_tasks.get(v["slide_id"], []))),
        })
    return rows


def redownload_action(slide_id: str, root_var: str = "$EAF_WSI_ROOT") -> str:
    """Exact resumable command (NOT executed by the audit). Downloads into a NEW file, never over the truncated one."""
    dst = f"{root_var}/datasets/downstream/wsi_level/surgen_v1/wsi/redownload/{slide_id}.czi"
    return (f"re-download from the official source (BioStudies S-BIAD1285): "
            f"mkdir -p \"$(dirname {dst})\" && curl -L --fail --retry 5 -C - -o \"{dst}\" \"{OFFICIAL_BASE_URL}/{slide_id}.czi\"; "
            f"resumable (-C -); expected size {OFFICIAL_SIZES.get(slide_id, 'unknown')} bytes; verify with "
            f"czi_reader.read_czi_metadata before replacing the truncated copy")


def missing_rows(excluded: list[dict]) -> list[dict]:
    rows = []
    for e in excluded:
        off = e["size_bytes_official"]
        rows.append({
            "dataset": DATASET, "task": e["tasks_affected"], "item_type": "slide", "item_id": e["slide_id"],
            "reason": e["excluded_reason"], "action": redownload_action(e["slide_id"]),
            "size_gb_estimate": round(int(off) / 1e9, 3) if off != "" else "",
        })
    return rows


# ---------------------------------------------------------------------------------- readiness rows


def gpu_commands(n_slides: int, wsi_rel: str = "datasets/downstream/wsi_level/surgen_v1/wsi/SR386_WSIs") -> list[str]:
    """Exact GPU-time sequence, mirrored from scripts/runs/run_pathobench_core_precompute.sh (flags copied verbatim).

    Paths use $EAF_WSI_ROOT; the runtime env is eaf_env (or any env used by that script). The TRIDENT custom list is
    the frozen ``surgen_trident_custom_list.csv`` (column ``wsi`` = file name relative to --wsi-dir).
    """
    W = "$EAF_WSI_ROOT"
    lst = f"{W}/manifests/pathobench_readiness_v1/surgen/surgen_trident_custom_list.csv"
    job = f"{W}/datasets/downstream/wsi_level/{CACHE_KEY}/artifacts/trident"
    run = f"{W}/logs/{CACHE_KEY}_precompute"
    wsi = f"{W}/{wsi_rel}"
    seg = ("python scripts/features/wsi_preprocess.py --trident-repo ${{TRIDENT_REPO:?set TRIDENT_REPO to your TRIDENT checkout}} "
           f"--wsi-dir {wsi} --job-dir {job} --stages {{stage}} --custom-list-of-wsis {lst} --segmenter grandqc "
           "--mag 20 --patch-size 512 --overlap 0 --max-workers 16 --clear-dead-locks --dead-lock-max-age-hours 1")
    return [
        "export PYTHONPATH=$PWD && conda activate eaf_env   # EAF_WSI_ROOT must already be set",
        "python -m pip install pylibCZIrw==6.1.0",
        f"mkdir -p {run}",
        seg.format(stage="seg"),
        seg.format(stage="coords"),
        f"python scripts/runs/_precompute_helpers.py build-slides --manifest {lst} --wsi-dir {wsi} --out {run}/slides.csv",
        f"python scripts/runs/_precompute_helpers.py build-coords-registry --job-dir {job} --slides {run}/slides.csv "
        f"--out {run}/coords_registry.csv --allow-missing ''",
        f"python scripts/eaf.py cache tile --data-root {W} --slides {run}/slides.csv --coords-registry {run}/coords_registry.csv "
        f"--output-dir {W}/caches/tile_eaf/{CACHE_KEY}/conch_v15 --encoder conch_v15 --early-layer 2 --input-mag 20 "
        f"--patch-size 512 --stride 512 --input-mpp 0.5 --storage-dtype float16 --dataset {CACHE_KEY} --num-workers 8",
        f"python scripts/eaf.py cache tile --data-root {W} --slides {run}/slides.csv --coords-registry {run}/coords_registry.csv "
        f"--output-dir {W}/caches/tile_eaf/{CACHE_KEY}/conch_v15__pruned_src02_keep15 "
        f"--pruned-adapter-ckpt {W}/checkpoints/frozen/conch15_titan/tile_eaf/src02_keep15/best.pt --prune-layer 2 --keep-ratio 0.15 "
        f"--input-mag 20 --patch-size 512 --stride 512 --input-mpp 0.5 --storage-dtype float16 --dataset {CACHE_KEY} --num-workers 8",
        f"python scripts/features/cache_wsi_teacher.py --tile-cache-dir {W}/caches/tile_eaf/{CACHE_KEY}/conch_v15 "
        f"--output-dir {W}/caches/wsi_eaf/{CACHE_KEY}/titan --model titan --storage-dtype float16 --patch-size-level0 2048",
        f"python scripts/features/export_wsi_eaf_embeddings.py --dataset-key {CACHE_KEY} --variant eaf_final --cohorts '' --device cuda:0 --patch-size-level0 2048",
    ]


GPU_UNDETERMINED_NOTES = (
    "GEOMETRY VERIFIED on CPU 2026-10-02 (results/audits/surgen_patch_geometry/, surgen_czi_read_validation/): TRIDENT buckets "
    "these slides as 80x, window 2048 px at level 0 (lattice step 2048, h5 patch_size_level0=2048, read at pyramid level 2 with no "
    "resize); TITAN's grid is contiguous only with --patch-size-level0 2048 (the reference value 512 would give a 4x sparse grid), so "
    "BOTH the Full teacher and the EAF exporter use 2048; effective FOV 227.8 um (-11% vs 256 um; Valentino has the same convention). "
    "CZI tile reading: OpenSlide cannot open these CZI (JPEG XR); the tile-cache step now reads them via pylibCZIrw (validated "
    "pixel-exact vs TRIDENT CZIWSI on 9 real windows). Run `python scripts/evaluation/smoke_czi_runtime.py` first. "
    "STILL NOT DETERMINABLE from the repo/CPU: (a) the segmenter for CZI H&E (grandqc per the reference script's rule; HEST is "
    "the fallback retry, never validated on CZI); (b) CONCH/TITAN behaviour at the -11% FOV and the contiguous 2048 grid vs the "
    "512 training geometry (needs a model run); (c) TRIDENT CZI throughput/seg wall time on 20-56 Gpx slides is unmeasured and "
    "multi-worker use of a per-worker CZI handle was not load-tested; (d) the Tile-EAF checkpoint sha256 gate of the reference "
    "script (verify-sha256 f5144983...) is not repeated here"
)


def disk_estimate(tiles_needed: int, n_slides_needed: int, bytes_per_tile: float) -> dict:
    full = tiles_needed * bytes_per_tile
    pruned = tiles_needed * bytes_per_tile  # pruned cache keeps all tiles (measured 5946 MB == 5946 MB on bracs_v1)
    titan = tiles_needed * TITAN_BYTES_PER_TILE
    trident = n_slides_needed * TRIDENT_BYTES_PER_SLIDE
    total = full + pruned + titan + trident
    return {"full_conch_gb": full / 1e9, "pruned_tile_eaf_gb": pruned / 1e9, "titan_teacher_gb": titan / 1e9,
            "trident_artifacts_gb": trident / 1e9, "total_gb": total / 1e9}


def task_row(task: str, mp: dict, counts: dict, fs: dict, manifest_rel: str, next_command: str, disk_gb: float,
             mpp_status: str, n_split_slides_total: int) -> dict:
    ttype = TASKS[task][1]
    notes = [
        f"coverage after excluding truncated slides = {mp['mapped_cases']}/{mp['split_cases']} = {mp['coverage']:.5f} "
        f"(>= {MIN_COVERAGE}); excluded: {','.join(mp['unreadable']) or 'none'} (truncated_download; see pathobench_missing_data.csv)",
        f"folds: {summarize_folds(fs)}; each case tested once={fs['each_case_tested_exactly_once']}; "
        f"counts={counts}; split ids joined on slide_id (case_id lost leading zeros for ids<100: "
        f"{mp['case_id_leading_zero_stripped_rows']} rows)",
        f"disk_estimate_gb is an ESTIMATE (Full CONCH + pruned + TITAN + TRIDENT for this task's slides; the cache is shared "
        f"across the 5 tasks, dataset-level estimate in the dataset row)",
        GPU_UNDETERMINED_NOTES,
    ]
    if task == "OS":
        notes.insert(0, f"{STATUS_OS}: secondary/exploratory (all {counts['events']} rows are deaths, {counts['censored']} censored; "
                        "selection on the event; not a population OS estimand); readiness below reflects DATA coverage only")
    if task == "ras_mutant_binary":
        notes.insert(0, "label-quality note (no action): 10 split rows are labelled 0 despite a detected mutation (KRAS codon 117 "
                        "assay FAIL forces 0 in the official split)")
    blocker = ""
    ready = mp["coverage"] >= MIN_COVERAGE and not mp["missing_raw"] and not mp["ambiguous"] and fs["each_case_tested_exactly_once"]
    state = "ready_for_gpu_extraction" if ready else "blocked_data"
    if not ready:
        blocker = (f"coverage {mp['coverage']:.4f} < {MIN_COVERAGE}" if mp["coverage"] < MIN_COVERAGE else "") + \
                  (f" missing_raw={len(mp['missing_raw'])} ambiguous={len(mp['ambiguous'])}" if mp["missing_raw"] or mp["ambiguous"] else "") + \
                  ("" if fs["each_case_tested_exactly_once"] else " k-fold structure")
        blocker = blocker.strip()
    return {
        "dataset": DATASET, "task": task,
        "raw_available": f"yes ({len(mp['mapped_readable'])}/{mp['n_split_slides']} split slides readable)",
        "raw_format": "czi", "mapped_cases": mp["mapped_cases"], "split_cases": mp["split_cases"],
        "coverage": round(mp["coverage"], 5), "mpp_status": mpp_status, "manifest_path": manifest_rel,
        "cache_full_status": "absent", "cache_eaf_status": "absent", "blocker": blocker, "readiness": state,
        "next_command": next_command if state == "ready_for_gpu_extraction" else "", "disk_estimate_gb": round(disk_gb, 2),
        "notes": " | ".join(notes),
    }


# ---------------------------------------------------------------------------- runtime / integrity


def runtime_check() -> dict:
    """Is pylibCZIrw importable in the CURRENT interpreter? (no side effects beyond an import attempt)"""
    spec = importlib.util.find_spec("pylibCZIrw")
    info = {"interpreter": sys.executable, "pylibCZIrw_importable": False, "pylibCZIrw_version": None,
            "install_command": "python -m pip install pylibCZIrw==6.1.0  (run in the runtime env, e.g. eaf_env; declared in environment.yml)"}
    if spec is not None:
        try:
            import pylibCZIrw  # noqa: F401

            info["pylibCZIrw_importable"] = True
            try:
                from importlib import metadata

                info["pylibCZIrw_version"] = metadata.version("pylibCZIrw")
            except Exception:
                pass
        except Exception as exc:
            info["import_error"] = repr(exc)[:200]
    return info


def raw_fingerprint(paths: list[Path]) -> str:
    """sha256 over the sorted 'name size mtime_ns' listing of the given files (stat only; no content is read)."""
    h = hashlib.sha256()
    for p in sorted(paths, key=str):
        st = p.stat()
        h.update(f"{p.name}\t{st.st_size}\t{st.st_mtime_ns}\n".encode())
    return h.hexdigest()
