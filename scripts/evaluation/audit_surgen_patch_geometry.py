#!/usr/bin/env python
"""CPU-only audit of the CZI / TRIDENT / TITAN patch geometry for SURGEN (SR386) BEFORE any GPU extraction.

Reconstructs (from code + real numbers) what ``--mag 20 --patch-size 512`` does to a 0.1112 um/px slide, what
``patch_size_level0`` TITAN must be given, what was passed for the existing cohorts and what that did to the
TITAN grid. Never extracts tiles/features, never runs a model, never touches a GPU (only CZI metadata, TRIDENT
``.h5`` attributes, cached ``coords.npy`` files and, for MPP only, OpenSlide property reads).

Usage:
    export EAF_WSI_ROOT=<store> OMP_NUM_THREADS=8
    python scripts/evaluation/audit_surgen_patch_geometry.py [--out-root DIR] [--n-slides 5]

Outputs (NEW dir ``<out-root>/<UTC-ts>/``): surgen_patch_geometry_audit.csv, geometry_hypotheses.csv,
existing_cohort_geometry.csv, existing_cohort_attr_scan.csv, fov_comparison.csv, verdict.json, report.md,
RUN_COMPLETE.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.wsi_pipeline.cpu_only import assert_no_cuda_initialised, enforce_cpu_only  # noqa: E402

enforce_cpu_only()  # BEFORE anything that could import torch

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime as dt  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402

from src.wsi_pipeline import patch_geometry as pg  # noqa: E402

REFERENCE_PATCH_SIZE_LEVEL0 = 512  # scripts/runs/run_pathobench_core_precompute.sh:611, cache_wsi_teacher.py:150
DEFAULT_COHORTS = ("bracs_v1", "ucla_lung_v1", "mut_het_rcc_v1", "valentino_v1", "tcga_v1", "cptac_v1")
TRIDENT_SUBDIR = "20x_512px_0px_overlap"

# file:line citations (checked 2026-10-02) ---------------------------------------------------------------
CITES = {
    "mag_bucket": "TRIDENT trident/wsi_objects/WSI.py:277-320 (_fetch_magnification: mpp<0.16 -> 80)",
    "patching_uses_nominal_mag": "TRIDENT trident/wsi_objects/WSI.py:736-737 (create_patcher(src_mag=self.mag, dst_mag=target_mag); measured MPP not passed)",
    "window_formula": "TRIDENT trident/wsi_objects/WSIPatcher.py:135-147 (src_pixel_size=10/src_mag; patch_size_src=round(patch_size*dst/src))",
    "step": "TRIDENT trident/wsi_objects/WSIPatcher.py:171-174 (step=patch_size_src-overlap_src; coords=col*step,row*step = level-0 top-left)",
    "level_choice": "TRIDENT trident/wsi_objects/WSIPatcher.py:366-371 (_prepare) + WSI.py:640-694 (get_best_level_and_custom_downsample, tol 0.1)",
    "tile_read_resize": "TRIDENT trident/wsi_objects/WSIPatcher.py:381-396 (read patch_size_level at level, resize to patch_size)",
    "attr": "TRIDENT trident/IO.py:673 (patch_size_level0 = patch_size*src_mag//target_mag, level-0 reference frame)",
    "czi_levels": "TRIDENT trident/wsi_objects/CZIWSI.py:88-104 (synthetic power-of-two pyramid) and :160-222 (read_region: roi in level-0 px, zoom=1/downsample)",
    "titan_grid": "TITAN HF vision_transformer.py:22-53 (grid=floor((xy-min)/patch_size_lv0); index_add_ SUMS colliding tiles)",
    "titan_alibi": "TITAN HF vision_transformer.py:539-561 (ALiBi = -slope*Euclidean distance in GRID units)",
    "titan_doc": "TITAN HF modeling_titan.py:24-32 ('patch_size_lv0: 1024 if slide is 40x, 512 if slide is 20x')",
    "repo_titan_call": "src/models/wsi/pruned_titan.py:59-86 (_titan_token_order uses the same floor-div and raises on collisions)",
    "teacher_flag": "scripts/features/cache_wsi_teacher.py:150 (--patch-size-level0 default 512, one global int, per-slide attr NOT read) and :99",
    "reference_script": "scripts/runs/run_pathobench_core_precompute.sh:611 (--patch-size-level0 512 for every cohort)",
    "tile_cache_read": "src/wsi_pipeline/patch_dataset.py:39-48,69-71 (window=patch_size_level0 attr read at level 0 via OpenSlide, BICUBIC resize to encoder input_size)",
    "tile_cache_flags_metadata_only": "src/wsi_pipeline/cache_contracts.py:68-71 + scripts/eaf.py:248-251 (input_mag/patch_size/stride/input_mpp only hashed into cache metadata; no pixel effect)",
    "tile_cache_reader": "src/wsi_pipeline/tile_cache_pipeline.py:256 (OpenSlideCoordinateDataset; no CZI backend anywhere in tile_cache_pipeline.py)",
}


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write_csv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})


def pick_quantile_slides(rows: list[dict], n: int) -> list[dict]:
    """Deterministic: sort by (n_pixels, slide_id), take indices round(q*(N-1)) for q in linspace(0,1,n)."""
    ordered = sorted(rows, key=lambda r: (int(r["width"]) * int(r["height"]), r["slide_id"]))
    idx = sorted({int(round(q * (len(ordered) - 1))) for q in np.linspace(0, 1, n)})
    return [ordered[i] for i in idx]


def _fnum(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------------------------------- SURGEN


def openslide_probe(path: Path) -> dict:
    """Header-level probe only: format detection and an open attempt (fails fast on JPEG XR)."""
    try:
        import openslide
    except Exception as exc:  # pragma: no cover
        return {"openslide_format": None, "openslide_open": f"openslide_unavailable:{exc!r}"}
    out = {"openslide_version": getattr(openslide, "__library_version__", None)}
    try:
        out["openslide_format"] = openslide.OpenSlide.detect_format(str(path))
    except Exception as exc:
        out["openslide_format"] = f"error:{exc!r}"
    try:
        s = openslide.OpenSlide(str(path))
        s.close()
        out["openslide_open"] = "ok"
    except Exception as exc:
        out["openslide_open"] = f"{type(exc).__name__}:{exc}"
    return out


def audit_surgen_slides(meta_rows: list[dict], czi_dir: Path | None, n: int, titan_fn, read_czi: bool = True):
    from src.wsi_pipeline import czi_reader

    chosen = pick_quantile_slides(meta_rows, n)
    slide_rows: list[dict] = []
    hyp_rows: list[dict] = []
    for r in chosen:
        sid = r["slide_id"]
        w, h, mpp_csv = int(r["width"]), int(r["height"]), _fnum(r.get("mpp_x"))
        info: dict = {}
        czi_path = (czi_dir / f"{sid}.czi") if czi_dir else None
        if read_czi and czi_path is not None and czi_path.is_file():
            info = czi_reader.read_czi_metadata(czi_path)
            w, h, mpp = int(info["width"]), int(info["height"]), float(info["mpp"])
        else:
            mpp = mpp_csv
        real_levels = info.get("level_downsamples") or [float(x) for x in str(r.get("level_downsamples", "1")).split(",")]
        trident_levels = pg.czi_level_downsamples(w, h)
        t = pg.trident_patching(mpp, trident_levels)
        ideal = t["window_px_ideal"]
        ideal_int = int(round(ideal))
        tiles_actual = pg.grid_tile_count(w, h, t["step_px"])
        tiles_ideal = pg.grid_tile_count(w, h, ideal_int)
        row = {
            "slide_id": sid, "n_pixels": w * h, "width": w, "height": h, "mpp_level0_um": mpp, "mpp_csv": mpp_csv,
            "czi_read_live": bool(info), "czi_origin": f"{info.get('origin_x')},{info.get('origin_y')}" if info else r.get("origin_x"),
            "czi_levels_reader": ",".join(f"{x:g}" for x in real_levels), "czi_levels_trident_synthetic": ",".join(f"{x:g}" for x in trident_levels),
            "levels_agree": [float(x) for x in real_levels] == [float(x) for x in trident_levels],
            "compression": info.get("compression") or r.get("compression"),
            **{k: t[k] for k in ("mag_bucket", "src_pixel_nominal_um", "downsample_nominal", "patch_size_src_px", "step_px",
                                 "level_used", "level_downsample", "patch_size_level_px", "resize_after_read", "patch_size_level0_attr",
                                 "fov_um_actual", "fov_um_target", "effective_mpp_um_per_px", "fov_scale_error")},
            "downsample_true": t["downsample_true"], "ideal_level": t["ideal_level"], "ideal_resize_factor": t["ideal_resize_factor"],
            "window_px_ideal": ideal, "window_ideal_is_integer": abs(ideal - round(ideal)) < 1e-9, "ideal_rounded_px": ideal_int,
            "ideal_round_error_px": t["ideal_round_error_px"],
            "ideal_round_error_um_per_tile": abs(t["ideal_round_error_px"]) * mpp,
            "ideal_drift_um_across_row": pg.positional_drift_um(w, mpp, ideal, ideal_int),
            "grid_tiles_actual_step": tiles_actual, "grid_tiles_ideal_step": tiles_ideal,
            "est_tissue_tiles_actual_x0.4": int(round(0.4 * tiles_actual)), "est_tissue_tiles_ideal_x0.4": int(round(0.4 * tiles_ideal)),
            "tile_count_ratio_actual_over_ideal": tiles_actual / tiles_ideal,
        }
        if czi_path is not None and czi_path.is_file():
            row.update(openslide_probe(czi_path))
        slide_rows.append(row)

        # synthetic lattices on the slide's own lattice dimensions, ~0.4 tissue fraction
        for lat_name, step in (("actual_trident_step", t["step_px"]), ("counterfactual_ideal_step", ideal_int)):
            cols, rows_ = -(-w // step), -(-h // step)
            xy = pg.synthetic_lattice(cols, rows_, step, tissue_fraction=0.4, seed=7)
            for hyp, p in (("H1_reference_512", 512), ("H2_ideal_window_rounded", ideal_int),
                           ("H3_trident_attr_step", t["patch_size_level0_attr"])):
                s = pg.titan_grid_stats(xy, p, titan_fn=titan_fn if len(xy) <= 20000 else None)
                s.update(pg.classify_patch_size(p, step))
                hyp_rows.append({"source": "synthetic_surgen_lattice", "slide_id": sid, "lattice": lat_name, "lattice_step_px": step,
                                 "hypothesis": hyp, "mpp_level0_um": mpp, **{k: s[k] for k in (
                                     "patch_size_lv0", "n_tiles", "n_cells", "collisions", "grid_h", "grid_w", "bbox_cells", "occupancy",
                                     "mean_nn_grid", "median_nn_grid", "titan_fn_agrees", "kind", "grid_spacing_units")},
                                 "grid_unit_um": p * mpp})
    return slide_rows, hyp_rows


# ---------------------------------------------------------------------------------- existing cohorts


def _read_attrs(h5path: Path) -> dict:
    import h5py

    with h5py.File(h5path, "r") as hh:
        a = dict(hh["coords"].attrs)
    return {"patch_size": int(a.get("patch_size", -1)), "patch_size_level0": int(a.get("patch_size_level0", -1)),
            "level0_magnification": int(a.get("level0_magnification", -1)), "overlap": int(a.get("overlap", 0))}


def _index_trident_h5(root: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    pdir = root / TRIDENT_SUBDIR / "patches"
    for p in sorted(pdir.glob("*_patches.h5")):
        out[p.name[: -len("_patches.h5")]] = p
    return out


def _index_tile_cache(d: Path) -> dict[str, Path]:
    return {p.name[:-5]: p for p in sorted(d.glob("*.npyd")) if (p / "coords.npy").is_file()}


def _mpp_for_slide(cohort_root: Path, slide_id: str, root: Path, cohort: str, manifest_mpp: dict[str, float]) -> tuple[float | None, str]:
    states = sorted((cohort_root / "artifacts" / "trident" / "wsi_states").glob(f"{slide_id}__*.json"))
    if slide_id in manifest_mpp:
        return manifest_mpp[slide_id], "custom_list_manifest_mpp"
    if states:
        try:
            ap = json.loads(states[0].read_text())["slide"]["abs_path"]
            import openslide

            s = openslide.OpenSlide(ap)
            v = _fnum(s.properties.get("openslide.mpp-x"))
            s.close()
            if v and 0.02 <= v <= 5.0:
                return v, "openslide_mpp-x"
            return None, f"openslide_mpp_implausible:{v}"
        except Exception as exc:
            return None, f"error:{exc!r}"
    return None, "no_state"


def _manifest_mpp(root: Path, cohort: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for p in sorted((root / "manifests" / cohort).glob("*custom_list_of_wsis.csv")):
        with p.open() as fh:
            for r in csv.DictReader(fh):
                if r.get("mpp") and r.get("wsi"):
                    v = _fnum(r["mpp"])
                    if v:
                        out[Path(r["wsi"]).stem] = v
    return out


def audit_existing_cohorts(root: Path, cohorts, per_class: int, titan_fn):
    wsi_level = root / "datasets" / "downstream" / "wsi_level"
    slide_rows, scan_rows, hyp_rows = [], [], []
    for cohort in cohorts:
        croot = wsi_level / cohort
        h5_index = _index_trident_h5(croot / "artifacts" / "trident")
        tile_index = _index_tile_cache(root / "caches" / "tile_eaf" / cohort / "conch_v15")
        titan_dir = root / "caches" / "wsi_eaf" / cohort / "titan"
        if not h5_index:
            scan_rows.append({"cohort": cohort, "status": "no_trident_patches", "n_slides": 0})
            continue
        classes: dict[tuple, list[str]] = {}
        for sid, p in h5_index.items():
            a = _read_attrs(p)
            classes.setdefault((a["patch_size_level0"], a["level0_magnification"], a["overlap"]), []).append(sid)
        mmpp = _manifest_mpp(root, cohort)
        for (p0, mag, ov), sids in sorted(classes.items()):
            scan_rows.append({"cohort": cohort, "status": "ok", "patch_size_level0_attr": p0, "level0_magnification": mag, "overlap": ov,
                              "n_slides": len(sids), "fraction": len(sids) / len(h5_index),
                              "teacher_patch_size_level0_passed": REFERENCE_PATCH_SIZE_LEVEL0,
                              "grid_spacing_units_under_used_value": p0 / REFERENCE_PATCH_SIZE_LEVEL0,
                              "n_slides_with_tile_cache": sum(s in tile_index for s in sids)})
            have = [s for s in sids if s in tile_index]
            pick = [have[i] for i in sorted({int(round(q * (len(have) - 1))) for q in np.linspace(0, 1, min(per_class, len(have)))})] if have else []
            for sid in pick:
                coords = np.load(tile_index[sid] / "coords.npy", mmap_mode="r")[:, :2].astype(np.int64)
                est = pg.estimate_lattice_step(coords)
                mpp, mpp_src = _mpp_for_slide(croot, sid, root, cohort, mmpp)
                ideal = 512 * 0.5 / mpp if mpp else None
                tcoords_path = titan_dir / f"{sid}.npyd" / "coords.npy"
                same = None
                if tcoords_path.is_file():
                    same = bool(np.array_equal(np.load(tcoords_path, mmap_mode="r")[:, :2], coords))
                row = {"cohort": cohort, "slide_id": sid, "n_tiles": len(coords), "patch_size_level0_attr": p0,
                       "level0_magnification_attr": mag, "overlap": ov, "min_diff_x": est["min_diff_x"], "min_diff_y": est["min_diff_y"],
                       "gcd_x": est["gcd_x"], "gcd_y": est["gcd_y"], "empirical_step_px": est["step_estimate"],
                       "step_equals_attr": est["gcd_x"] == est["gcd_y"] == p0 or est["step_estimate"] == p0,
                       "mpp_level0_um": mpp, "mpp_source": mpp_src, "ideal_window_px_512at0.5um": ideal,
                       "step_over_ideal_window": (est["step_estimate"] / ideal) if (ideal and est["step_estimate"]) else None,
                       "fov_um_actual": (p0 * mpp) if mpp else None,
                       "teacher_patch_size_level0_passed": REFERENCE_PATCH_SIZE_LEVEL0,
                       "teacher_value_evidence": "default/hard-coded 512 (cache_wsi_teacher.py:150; precompute script:611; no per-cohort override found; not recorded in cache bytes)",
                       "titan_cache_coords_identical_to_tile_cache": same}
                for tag, p in (("used_512", REFERENCE_PATCH_SIZE_LEVEL0), ("attr", p0)):
                    s = pg.titan_grid_stats(coords, p, titan_fn=titan_fn if len(coords) <= 20000 else None)
                    s.update(pg.classify_patch_size(p, int(est["step_estimate"] or p0)))
                    row.update({f"{tag}_n_cells": s["n_cells"], f"{tag}_collisions": s["collisions"], f"{tag}_occupancy": s["occupancy"],
                                f"{tag}_mean_nn_grid": s["mean_nn_grid"], f"{tag}_kind": s["kind"]})
                    hyp_rows.append({"source": f"real_coords:{cohort}", "slide_id": sid, "lattice": "real", "lattice_step_px": est["step_estimate"],
                                     "hypothesis": "used_512" if tag == "used_512" else "attr_step", "mpp_level0_um": mpp,
                                     **{k: s[k] for k in ("patch_size_lv0", "n_tiles", "n_cells", "collisions", "grid_h", "grid_w", "bbox_cells",
                                                           "occupancy", "mean_nn_grid", "median_nn_grid", "titan_fn_agrees", "kind", "grid_spacing_units")},
                                     "grid_unit_um": p * mpp if mpp else None})
                slide_rows.append(row)
    return slide_rows, scan_rows, hyp_rows


def scan_histai(root: Path, max_files: int = 1200) -> list[dict]:
    base = root / "datasets" / "pretraining" / "histai_eaf_wsi_v1" / "processed" / "trident"
    rows: list[dict] = []
    if not base.is_dir():
        return rows
    for sub in sorted(p for p in base.iterdir() if p.is_dir()):
        files = sorted((sub / TRIDENT_SUBDIR / "patches").glob("*_patches.h5"))
        if not files:
            continue
        stride = max(1, len(files) // max(1, max_files // 8))
        cls: dict = {}
        for f in files[::stride]:
            try:
                a = _read_attrs(f)
            except Exception:
                continue
            cls[(a["patch_size_level0"], a["level0_magnification"])] = cls.get((a["patch_size_level0"], a["level0_magnification"]), 0) + 1
        for (p0, mag), n in sorted(cls.items()):
            rows.append({"cohort": f"histai:{sub.name}", "status": "ok_strided_sample", "patch_size_level0_attr": p0, "level0_magnification": mag,
                         "n_slides": n, "n_files_total": len(files), "teacher_patch_size_level0_passed": REFERENCE_PATCH_SIZE_LEVEL0,
                         "grid_spacing_units_under_used_value": p0 / REFERENCE_PATCH_SIZE_LEVEL0})
    return rows


# ---------------------------------------------------------------------------------------- verdict


def build_fov_table(surgen_rows, cohort_rows, scan_rows) -> list[dict]:
    out: list[dict] = []
    for r in cohort_rows:
        if r.get("mpp_level0_um"):
            out.append({"dataset": r["cohort"], "n_slides_in_class": next((s["n_slides"] for s in scan_rows if s["cohort"] == r["cohort"]
                                                                           and s.get("patch_size_level0_attr") == r["patch_size_level0_attr"]), None),
                        "mpp_level0_um": r["mpp_level0_um"], "target_mpp_um": 0.5, "trident_window_px_level0": r["patch_size_level0_attr"],
                        "ideal_window_px": r["ideal_window_px_512at0.5um"], "fov_um": r["fov_um_actual"], "fov_target_um": 256.0,
                        "fov_error": r["fov_um_actual"] / 256.0 - 1.0, "patch_size_level0_passed_to_titan": REFERENCE_PATCH_SIZE_LEVEL0,
                        "grid_spacing_units": r["patch_size_level0_attr"] / REFERENCE_PATCH_SIZE_LEVEL0,
                        "collisions_at_used_value": r["used_512_collisions"], "required_patch_size_level0": r["patch_size_level0_attr"],
                        "source": f"real:{r['slide_id']}"})
    for r in surgen_rows:
        out.append({"dataset": "surgen_v1", "n_slides_in_class": None, "mpp_level0_um": r["mpp_level0_um"], "target_mpp_um": 0.5,
                    "trident_window_px_level0": r["patch_size_level0_attr"], "ideal_window_px": r["window_px_ideal"], "fov_um": r["fov_um_actual"],
                    "fov_target_um": 256.0, "fov_error": r["fov_scale_error"], "patch_size_level0_passed_to_titan": REFERENCE_PATCH_SIZE_LEVEL0,
                    "grid_spacing_units": r["patch_size_level0_attr"] / REFERENCE_PATCH_SIZE_LEVEL0, "collisions_at_used_value": 0,
                    "required_patch_size_level0": r["patch_size_level0_attr"], "source": f"predicted:{r['slide_id']}"})
    # de-duplicate per (dataset, window) keeping first
    seen, dedup = set(), []
    for r in out:
        k = (r["dataset"], r["trident_window_px_level0"], round(r["mpp_level0_um"] or 0, 3) if r["dataset"] != "surgen_v1" else 0)
        if r["dataset"] == "surgen_v1" or k not in seen:
            seen.add(k)
            dedup.append(r)
    return dedup


def build_verdict(surgen_rows, hyp_rows, cohort_rows, scan_rows, histai_rows) -> dict:
    attrs = sorted({r["patch_size_level0_attr"] for r in surgen_rows})
    steps = [r["step_px"] for r in surgen_rows]
    coll = {}
    for h in ("H1_reference_512", "H2_ideal_window_rounded", "H3_trident_attr_step"):
        coll[h] = int(sum(r["collisions"] for r in hyp_rows if r["source"] == "synthetic_surgen_lattice" and r["hypothesis"] == h
                          and r["lattice"] == "actual_trident_step"))
    emp = [r["empirical_step_px"] for r in cohort_rows if r["empirical_step_px"]]
    emp_ok = all(r["step_equals_attr"] for r in cohort_rows) if cohort_rows else None
    required = int(attrs[0]) if len(attrs) == 1 else None
    dec = pg.decide_verdict(trident_attr=required or 0, empirical_steps=steps, reference_value=REFERENCE_PATCH_SIZE_LEVEL0,
                            hypothesis_collisions=coll) if required else {"patch_size_level0_required": None, "reference_command_correct": None}
    per_cohort = {}
    for s in scan_rows:
        if s.get("status") == "ok":
            per_cohort.setdefault(s["cohort"], []).append({"patch_size_level0_attr": s["patch_size_level0_attr"], "n_slides": s["n_slides"],
                                                           "passed_to_teacher": REFERENCE_PATCH_SIZE_LEVEL0,
                                                           "grid_spacing_units": s["grid_spacing_units_under_used_value"]})
    wrong = sorted({c for c, lst in per_cohort.items() if any(x["patch_size_level0_attr"] != REFERENCE_PATCH_SIZE_LEVEL0 for x in lst)})
    fov_err = [r["fov_scale_error"] for r in surgen_rows]
    surgen_cmd = ("python scripts/features/cache_wsi_teacher.py --tile-cache-dir $EAF_WSI_ROOT/caches/tile_eaf/surgen_v1/conch_v15 "
                  "--output-dir $EAF_WSI_ROOT/caches/wsi_eaf/surgen_v1/titan --model titan --storage-dtype float16 "
                  f"--patch-size-level0 {required}") if required else None
    openslide_fail = [r.get("openslide_open") for r in surgen_rows if r.get("openslide_open")]
    return {
        "patch_size_level0_required": required,
        "patch_size_level0_required_scope": "SURGEN (all slides: MPP<0.16 -> TRIDENT 80x bucket); equals the TRIDENT coords step",
        "reference_command_correct": dec.get("reference_command_correct"),
        "reference_command_effect": dec.get("reference_effect"),
        "corrected_flags": {
            "cache_wsi_teacher.py": f"--patch-size-level0 {required}" if required else None,
            "build-coords-registry": "no change: it only records the TRIDENT patches path; patch_size_level0 is read from the h5 'coords' attribute by the tile-cache step",
            "wsi_preprocess.py": "no change needed for geometry (--mag 20 --patch-size 512 --overlap 0 gives window 2048 px level 0 = 227.7 um); see fov caveat",
            "eaf.py cache tile": "flags --input-mag/--patch-size/--stride/--input-mpp are metadata labels only; the pixel window is the h5 attribute patch_size_level0 (2048), resized to 448",
            "corrected_teacher_command": surgen_cmd,
        },
        "surgen": {
            "mag_bucket": sorted({r["mag_bucket"] for r in surgen_rows}), "step_px": sorted(set(steps)), "attr": attrs,
            "fov_um": round(float(np.mean([r["fov_um_actual"] for r in surgen_rows])), 2), "fov_scale_error_mean": float(np.mean(fov_err)),
            "effective_mpp_um_per_px": round(float(np.mean([r["effective_mpp_um_per_px"] for r in surgen_rows])), 4),
            "level_used": sorted({r["level_used"] for r in surgen_rows}), "resize_after_read": sorted({r["resize_after_read"] for r in surgen_rows}),
            "ideal_window_px": round(float(np.mean([r["window_px_ideal"] for r in surgen_rows])), 2),
            "tile_count_inflation_vs_readiness_estimate": round(float(np.mean([r["tile_count_ratio_actual_over_ideal"] for r in surgen_rows])), 3),
            "hypothesis_collisions_on_actual_lattice": coll,
            "openslide_open_results": sorted(set(openslide_fail)),
        },
        "existing_cohorts": {"teacher_patch_size_level0_passed": REFERENCE_PATCH_SIZE_LEVEL0, "per_cohort_classes": per_cohort,
                             "cohorts_where_512_differs_from_required": wrong, "empirical_step_equals_attr_all_checked": emp_ok,
                             "histai_pretraining_attr_scan": histai_rows[:30]},
        "evidence": [{"claim": k, "source": v} for k, v in CITES.items()] + [
            {"claim": "empirical: saved coords step == TRIDENT patch_size_level0 attr (== window under nominal magnification) for all checked slides",
             "source": "existing_cohort_geometry.csv", "value": emp_ok},
            {"claim": "TITAN grid with p == step is contiguous (nn spacing 1.0); p=512 on step 2048 gives spacing 4; p=2303 > step 2048 gives colliding cells",
             "source": "geometry_hypotheses.csv", "value": coll}],
        "unverified": [
            "Effect of the sparse (spacing 2/4) TITAN grids on embedding quality for existing cohorts: needs a TITAN forward pass (forbidden in this audit).",
            "Whether the existing teacher caches were all produced with --patch-size-level0 512: the value is not stored in the cache bytes/metadata; inferred from the script default, the precompute script and recorded distillation configs (performance_report summaries).",
            "Whether CONCH v1.5 / TITAN embeddings are robust to the -11% FOV (0.445 um/px at level 2) of SURGEN tiles: needs model runs.",
            "Real pixel decode of a SURGEN window through TRIDENT CZIWSI.read_region (pylibCZIrw JPEG-XR) was not run (tile extraction forbidden); only metadata/header probes.",
            "Valentino true MPP: manifest says 0.11 (set 2026-09-26), catalog says 0.44, TIFF tag is unusable (115454); the TRIDENT window (2048, 80x bucket) follows the manifest value.",
            "Whether TRIDENT's installed CZI reader path (pylibCZIrw 6.1.0) opens all 423 JpgXr slides: only the audited sample's metadata was read.",
        ],
        "blockers": ([
            "scripts/eaf.py cache tile reads pixels with OpenSlide (patch_dataset.py:66, tile_cache_pipeline.py:256); OpenSlide 4.0.1 detects CZI as 'zeiss' but cannot open JpgXr slides "
            f"({'; '.join(sorted(set(openslide_fail)))}). The Tile-EAF/CONCH stage therefore cannot run on SURGEN as is: it needs a CZI backend (e.g. TRIDENT CZIWSI / pylibCZIrw read_region at level 0 with window=patch_size_level0 then resize to 448) -- or use TRIDENT's own patch-feature extraction."
        ] if openslide_fail and any("JPEG XR" in str(x) for x in openslide_fail) else []),
    }


def render_report(v: dict, surgen_rows, scan_rows, fov_rows, hyp_rows, histai_rows, out: Path) -> None:
    L = ["# SURGEN patch geometry audit (CPU-only)", "", f"Generated {_now()}; no GPU, no extraction, no model run.", "",
         "## Verdict", "",
         f"* `patch_size_level0` required for SURGEN: **{v['patch_size_level0_required']}** (= TRIDENT lattice step = `patch_size_level0` h5 attribute).",
         f"* Reference command (`--patch-size-level0 512`) correct: **{v['reference_command_correct']}** -- effect: {v['reference_command_effect']}.",
         f"* TRIDENT `--mag 20 --patch-size 512` on 0.1112 um/px slides uses the NOMINAL 80x bucket (0.125 um/px): window 2048 px = {v['surgen']['fov_um']} um "
         f"({v['surgen']['fov_scale_error_mean']*100:.1f}% vs 256 um), read at CZI level 2 with no resize (effective {v['surgen']['effective_mpp_um_per_px']} um/px, not 0.5).",
         f"* The ideal MPP-aware window is {v['surgen']['ideal_window_px']} px (level 2 + resize x1.124) but TRIDENT never produces it; feeding 2302/2303 to TITAN would MERGE tiles "
         f"(collisions on the actual lattice: {v['surgen']['hypothesis_collisions_on_actual_lattice']}).",
         f"* Tile counts are {v['surgen']['tile_count_inflation_vs_readiness_estimate']}x the readiness estimate (step 2048 not 2302).", "",
         "## Blockers", ""] + [f"* {b}" for b in v["blockers"]] + ["", "## SURGEN slides (quantile sample)", "",
         "| slide | px | MPP | levels | mag | window | level | resize | FOV um | eff. um/px | ideal window | tiles(actual/ideal) | OpenSlide |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in surgen_rows:
        L.append(f"| {r['slide_id']} | {r['n_pixels']/1e9:.1f}G | {r['mpp_level0_um']:.5f} | {r['czi_levels_reader'].count(',')+1} | {r['mag_bucket']}x | {r['patch_size_src_px']} | {r['level_used']} | "
                 f"{r['resize_after_read']} | {r['fov_um_actual']:.1f} | {r['effective_mpp_um_per_px']:.4f} | {r['window_px_ideal']:.1f} | {r['grid_tiles_actual_step']}/{r['grid_tiles_ideal_step']} | {str(r.get('openslide_open'))[:48]} |")
    L += ["", "## FOV comparison", "", "| dataset | MPP0 | window px | FOV um | err | p passed | grid spacing | collisions | required p |", "|---|---|---|---|---|---|---|---|---|"]
    for r in fov_rows:
        L.append(f"| {r['dataset']} | {r['mpp_level0_um']:.4f} | {r['trident_window_px_level0']} | {r['fov_um']:.1f} | {r['fov_error']*100:+.1f}% | {r['patch_size_level0_passed_to_titan']} | "
                 f"{r['grid_spacing_units']:.0f} | {r['collisions_at_used_value']} | {r['required_patch_size_level0']} |")
    L += ["", "## Existing cohorts: attribute scan (TRIDENT h5) vs teacher value 512", "", "| cohort | attr | mag | slides | spacing under 512 |", "|---|---|---|---|---|"]
    for s in scan_rows + histai_rows:
        if s.get("status", "").startswith("ok"):
            L.append(f"| {s['cohort']} | {s['patch_size_level0_attr']} | {s['level0_magnification']} | {s['n_slides']} | x{s['grid_spacing_units_under_used_value']:.0f} |")
    L += ["", "## Not verifiable without a model run", ""] + [f"* {u}" for u in v["unverified"]]
    L += ["", "## Evidence (file:line)", ""] + [f"* {e['claim']}: {e['source']}" for e in v["evidence"] if isinstance(e["source"], str)]
    (out / "report.md").write_text("\n".join(L) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    root_default = os.environ.get("EAF_WSI_ROOT")
    ap.add_argument("--data-root", default=root_default)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--metadata-csv", default=None)
    ap.add_argument("--czi-dir", default=None)
    ap.add_argument("--n-slides", type=int, default=5)
    ap.add_argument("--per-class", type=int, default=3, help="existing-cohort slides per patch_size_level0 class")
    ap.add_argument("--cohorts", nargs="*", default=list(DEFAULT_COHORTS))
    ap.add_argument("--no-czi-read", action="store_true", help="use the metadata CSV only (tests)")
    ap.add_argument("--skip-existing-cohorts", action="store_true")
    args = ap.parse_args(argv)
    if not args.data_root:
        ap.error("EAF_WSI_ROOT / --data-root is required")
    root = Path(args.data_root)
    out_root = Path(args.out_root) if args.out_root else root / "results" / "audits" / "surgen_patch_geometry"
    out = out_root / _now()
    out.mkdir(parents=True, exist_ok=False)
    meta_csv = Path(args.metadata_csv) if args.metadata_csv else root / "results" / "audits" / "surgen_readiness" / "surgen_slide_metadata.csv"
    czi_dir = Path(args.czi_dir) if args.czi_dir else root / "datasets" / "downstream" / "wsi_level" / "surgen_v1" / "wsi" / "SR386_WSIs"
    with meta_csv.open() as fh:
        meta = [r for r in csv.DictReader(fh) if _fnum(r.get("mpp_x")) and r.get("width")]
    titan_fn = pg.load_titan_preprocess()

    surgen_rows, hyp_rows = audit_surgen_slides(meta, czi_dir, args.n_slides, titan_fn, read_czi=not args.no_czi_read)
    cohort_rows, scan_rows, hyp_real = ([], [], []) if args.skip_existing_cohorts else audit_existing_cohorts(root, args.cohorts, args.per_class, titan_fn)
    histai_rows = [] if args.skip_existing_cohorts else scan_histai(root)
    fov_rows = build_fov_table(surgen_rows, cohort_rows, scan_rows)
    verdict = build_verdict(surgen_rows, hyp_rows, cohort_rows, scan_rows, histai_rows)
    verdict["titan_preprocess_function_used"] = getattr(titan_fn, "__source_path__", None)

    write_csv(out / "surgen_patch_geometry_audit.csv", surgen_rows)
    write_csv(out / "geometry_hypotheses.csv", hyp_rows + hyp_real)
    write_csv(out / "existing_cohort_geometry.csv", cohort_rows)
    write_csv(out / "existing_cohort_attr_scan.csv", scan_rows + histai_rows)
    write_csv(out / "fov_comparison.csv", fov_rows)
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2, default=str))
    render_report(verdict, surgen_rows, scan_rows, fov_rows, hyp_rows, histai_rows, out)
    assert_no_cuda_initialised()
    (out / "RUN_COMPLETE.json").write_text(json.dumps({"status": "complete", "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                                                       "cpu_only": True, "gpu_used": False, "extraction_run": False, "raw_unchanged": True}, indent=2))
    print(f"[audit_surgen_patch_geometry] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
