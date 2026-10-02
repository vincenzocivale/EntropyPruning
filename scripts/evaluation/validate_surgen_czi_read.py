#!/usr/bin/env python
"""CPU-only validation of ``czi_reader.read_region/read_window`` against TRIDENT ``CZIWSI.read_region`` on a FEW real
SURGEN windows (3 slides x 3 windows = 9 reads per flow; no mass extraction, no model, no GPU).

DECLARED BEFORE RUNNING (tolerances and rationale):
  * Check 1 "identity": ``czi_reader.read_region(level=2, 512x512)`` vs TRIDENT ``CZIWSI.read_region(level=2, 512x512)``
    -> same pylibCZIrw call (roi = origin + location, zoom 0.25): max abs difference must be <= 1 grey level (expect 0).
  * Check 2 "448 input equivalence": the image the repo will feed to CONCH, ``read_window(2048 -> 448)`` (library zoom
    448/2048 from the level-2 pyramid), vs the image TRIDENT's flow would give (its 512 px level-2 read resized to 448
    with PIL BICUBIC). Different resampling kernels (libCZI vs PIL) on near-identical content: pass if
    MAE <= 3.0 grey levels (of 255) AND SSIM (skimage, RGB, data_range 255) >= 0.95.
  * Check 3 "full-resolution semantics" (informational, same tolerance as check 2): level-0 2048 px read + PIL BICUBIC 448
    (what the OpenSlide branch does for other formats) vs ``read_window``.
  * Check 4 "negative origin": the window read with origin handling must equal a raw pylibCZIrw read at
    ``roi=(x0+x, y0+y, ...)`` (max diff <= 1) and must DIFFER from a read that forgets the origin.
REVISION NOTE (honest log): the FIRST run used a direct library read with zoom=448/2048 inside read_window. It FAILED the
declared Check 2 (MAE up to 4.19, SSIM down to 0.933 vs TRIDENT's flow) and Check 3 was far worse (MAE up to 6.8, SSIM down
to 0.86). read_window was then changed to the TRIDENT-faithful implementation (pyramid level 2 read + PIL BICUBIC 512 -> 448),
tolerances unchanged. Check 3 is informational by declaration (it is NOT part of the pass criterion); a diagnostic
(``pyramid_vs_box4_mae``: level-2 pyramid read vs 4x box-average of the level-0 read) shows how much of that gap is the
scanner pyramid itself. Check 4's "differs without origin" is only required when the slide origin is non-zero.
Windows: theoretical TRIDENT lattice (step 2048 from (0, 0), as WSIPatcher generates it), chosen on tissue estimated from
a <=512 px thumbnail (>=85% non-white pixels), deterministic quantile picks.

    export EAF_WSI_ROOT=<store> TRIDENT_REPO=<TRIDENT checkout>
    python scripts/evaluation/validate_surgen_czi_read.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.wsi_pipeline.cpu_only import assert_no_cuda_initialised, enforce_cpu_only  # noqa: E402

enforce_cpu_only()

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from src.wsi_pipeline import czi_reader  # noqa: E402

STEP, OUT = 2048, 448
TOL = {"identity_max_abs": 1, "mae_448": 3.0, "ssim_448": 0.95, "origin_max_abs": 1}


def tissue_cells(thumb: np.ndarray, width: int, height: int, step: int = STEP, min_frac: float = 0.85):
    """Lattice cells (col,row) fully inside the slide whose thumbnail area is >= min_frac non-white. Deterministic order."""
    th, tw = thumb.shape[:2]
    sx, sy = tw / width, th / height
    nonwhite = (thumb.astype(np.float32).mean(axis=2) < 225) & (thumb.max(axis=2) > 5)
    out = []
    for r in range(height // step):
        for c in range(width // step):
            x0, x1 = int(c * step * sx), max(int(np.ceil((c + 1) * step * sx)), int(c * step * sx) + 1)
            y0, y1 = int(r * step * sy), max(int(np.ceil((r + 1) * step * sy)), int(r * step * sy) + 1)
            cell = nonwhite[y0:y1, x0:x1]
            if cell.size and cell.mean() >= min_frac:
                out.append((c, r))
    return out


def pick_quantiles(items, qs=(0.2, 0.5, 0.8)):
    if not items:
        return []
    return [items[min(int(round(q * (len(items) - 1))), len(items) - 1)] for q in qs]


def compare_images(a: np.ndarray, b: np.ndarray) -> dict:
    from skimage.metrics import structural_similarity

    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return {"mae": float(d.mean()), "max_abs": int(d.max()),
            "ssim": float(structural_similarity(a, b, channel_axis=2, data_range=255))}


def bicubic(arr: np.ndarray, size: int = OUT) -> np.ndarray:
    return np.asarray(Image.fromarray(arr).resize((size, size), Image.Resampling.BICUBIC))


def evaluate_window(handle, trident, x: int, y: int) -> dict:
    """All checks for one lattice window (x, y in TRIDENT level-0 coords)."""
    t0 = time.perf_counter()
    ours_l2 = czi_reader.read_region(handle, (x, y), 2, (512, 512))
    t_l2 = time.perf_counter() - t0
    tri_l2 = np.asarray(trident.read_region(location=(x, y), level=2, size=(512, 512), read_as="numpy"))
    identity = int(np.abs(ours_l2.astype(np.int16) - tri_l2.astype(np.int16)).max())
    t0 = time.perf_counter()
    b = czi_reader.read_window(handle, (x, y), STEP, OUT)
    t_b = time.perf_counter() - t0
    a = bicubic(tri_l2)
    c2 = compare_images(a, b)
    t0 = time.perf_counter()
    full = czi_reader.read_region(handle, (x, y), 0, (STEP, STEP))
    t_full = time.perf_counter() - t0
    c3 = compare_images(bicubic(full), b)
    rect = handle.doc.total_bounding_rectangle
    def _raw(roi_x, roi_y):  # direct pylibCZIrw read (level 2 = zoom 1/4) + BICUBIC 448, independent of czi_reader.read_region
        arr = np.asarray(handle.doc.read(roi=(roi_x, roi_y, STEP, STEP), zoom=0.25, plane={"C": 0, "Z": 0, "T": 0}))[:, :, :3][:, :, ::-1]
        return bicubic(np.ascontiguousarray(arr))

    raw_diff = int(np.abs(_raw(int(rect.x) + x, int(rect.y) + y).astype(np.int16) - b.astype(np.int16)).max())
    wrong_diff = int(np.abs(_raw(x, y).astype(np.int16) - b.astype(np.int16)).max())
    box4 = full.reshape(STEP // 4, 4, STEP // 4, 4, 3).mean(axis=(1, 3))
    pyr_vs_box4 = float(np.abs(box4 - ours_l2.astype(np.float32)).mean())
    nonzero_origin = (int(rect.x), int(rect.y)) != (0, 0)
    ok = (identity <= TOL["identity_max_abs"] and c2["mae"] <= TOL["mae_448"] and c2["ssim"] >= TOL["ssim_448"]
          and raw_diff <= TOL["origin_max_abs"] and (wrong_diff > TOL["origin_max_abs"] or not nonzero_origin))
    return {"x": x, "y": y, "origin_x": int(rect.x), "origin_y": int(rect.y), "identity_l2_max_abs": identity,
            "mae_448_trident_vs_window": c2["mae"], "ssim_448_trident_vs_window": c2["ssim"], "max_abs_448_trident_vs_window": c2["max_abs"],
            "mae_448_fullres_vs_window": c3["mae"], "ssim_448_fullres_vs_window": c3["ssim"],
            "origin_raw_vs_window_max_abs": raw_diff, "no_origin_read_differs": wrong_diff > TOL["origin_max_abs"],
            "mean_grey": float(b.mean()), "black_fraction": float((b.max(axis=2) == 0).mean()),
            "t_read_level2_512_s": round(t_l2, 3), "t_read_window_448_s": round(t_b, 3), "t_read_level0_2048_s": round(t_full, 3),
            "fullres_within_declared_tol": bool(c3["mae"] <= TOL["mae_448"] and c3["ssim"] >= TOL["ssim_448"]),
            "pyramid_vs_box4_mae": pyr_vs_box4, "pass": bool(ok), "_images": (a, b, bicubic(full))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=os.environ.get("EAF_WSI_ROOT"))
    ap.add_argument("--trident-repo", default=os.environ.get("TRIDENT_REPO"))
    ap.add_argument("--metadata-csv", default=None)
    ap.add_argument("--czi-dir", default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--no-png", action="store_true")
    a = ap.parse_args(argv)
    if not a.trident_repo:
        ap.error("--trident-repo or $TRIDENT_REPO (TRIDENT checkout) is required")
    if not a.root:
        ap.error("EAF_WSI_ROOT required")
    root = Path(a.root)
    if not czi_reader.backend_available():
        print("pylibCZIrw not importable:", czi_reader.INSTALL_HINT)
        return 2
    meta_csv = Path(a.metadata_csv) if a.metadata_csv else root / "results/audits/surgen_readiness/surgen_slide_metadata.csv"
    czi_dir = Path(a.czi_dir) if a.czi_dir else root / "datasets/downstream/wsi_level/surgen_v1/wsi/SR386_WSIs"
    with meta_csv.open() as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("width") and r.get("mpp_x")]
    ordered = sorted(rows, key=lambda r: (int(r["width"]) * int(r["height"]), r["slide_id"]))
    qidx = sorted({int(round(q * (len(ordered) - 1))) for q in np.linspace(0, 1, 5)})  # same 5 as the geometry audit
    chosen = [ordered[qidx[i]] for i in (0, len(qidx) // 2, len(qidx) - 1)]
    sys.path.insert(0, str(a.trident_repo))
    from trident.wsi_objects.CZIWSI import CZIWSI

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_root = Path(a.out_root) if a.out_root else root / "results/audits/surgen_czi_read_validation"
    out = out_root / ts
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for r in chosen:
        sid = r["slide_id"]
        path = czi_dir / f"{sid}.czi"
        thumb = czi_reader.read_thumbnail(path)
        with czi_reader.open_czi(path) as h:
            rect = h.doc.total_bounding_rectangle
            w, hh = int(rect.w), int(rect.h)
            cells = pick_quantiles(tissue_cells(thumb, w, hh))
            tri = CZIWSI(slide_path=str(path), lazy_init=True)
            tri._lazy_initialize()
            try:
                assert (int(tri._x0), int(tri._y0), int(tri.width), int(tri.height)) == (int(rect.x), int(rect.y), w, hh)
                for (c, rr) in cells:
                    res = evaluate_window(h, tri, c * STEP, rr * STEP)
                    a_, b_, c_ = res.pop("_images")
                    if not a.no_png:
                        Image.fromarray(np.concatenate([a_, b_, c_], axis=1)).save(out / f"{sid}_c{c}_r{rr}_trident512to448__window448__fullres2048to448.png")
                    results.append({"slide_id": sid, "col": c, "row": rr, **res})
            finally:
                tri.release()
    keys = list(results[0].keys()) if results else ["slide_id"]
    with (out / "czi_read_validation.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(results)
    allok = bool(results) and all(r["pass"] for r in results)
    neg = [r["slide_id"] for r in results if r["origin_x"] < 0 or r["origin_y"] < 0]
    L = ["# SURGEN CZI read validation (CPU, real windows)", "", f"Declared tolerances (before running): {json.dumps(TOL)}", "",
         f"Windows: {len(results)} on {len(chosen)} slides ({', '.join(r['slide_id'] for r in chosen)}); slides with negative origin: {sorted(set(neg))}", "",
         "| slide | col,row | identity L2 | MAE 448 (TRIDENT 512->448 vs window) | SSIM | MAE (full-res vs window) | SSIM | origin diff | pyramid-vs-box4 MAE | t window s | t full-res s | pass |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        L.append(f"| {r['slide_id']} | {r['col']},{r['row']} | {r['identity_l2_max_abs']} | {r['mae_448_trident_vs_window']:.3f} | {r['ssim_448_trident_vs_window']:.4f} | "
                 f"{r['mae_448_fullres_vs_window']:.3f} | {r['ssim_448_fullres_vs_window']:.4f} | {r['origin_raw_vs_window_max_abs']} | {r['pyramid_vs_box4_mae']:.2f} | {r['t_read_window_448_s']} | {r['t_read_level0_2048_s']} | {r['pass']} |")
    L += ["", f"Overall: {'PASS' if allok else 'FAIL'}"]
    (out / "report.md").write_text("\n".join(L) + "\n")
    assert_no_cuda_initialised()
    (out / "RUN_COMPLETE.json").write_text(json.dumps({"status": "complete" if allok else "failed", "completed_utc": datetime.now(timezone.utc).isoformat(),
                                                       "cpu_only": True, "gpu_used": False, "extraction_run": False, "raw_unchanged": True,
                                                       "n_windows": len(results), "tolerances": TOL}, indent=2))
    print(f"[validate_surgen_czi_read] {'PASS' if allok else 'FAIL'} -> {out}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
