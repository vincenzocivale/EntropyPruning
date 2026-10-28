#!/usr/bin/env python
"""CPU audit of the TRIDENT tiling of the CPTAC extended DICOM cohorts (cache key ``cptac_v1_ext``).

Joins the staging report (``manifests/cptac_v1_ext/slides_report.csv``, written by ``scripts/features/stage_cptac_ext_dicom.py``:
verified MPP, pyramid, predicted TRIDENT geometry) with the coordinate files TRIDENT actually wrote and checks, per slide:

* the coordinate file exists and has > 0 tiles (otherwise the slide is listed as ``no_coords``, never dropped silently);
* the ``patch_size_level0`` attribute equals the PREDICTED value (``patch_geometry.trident_patching``: 512 at the 20x bucket,
  1024 at 40x) and the EMPIRICAL lattice step of the coordinates (``patch_geometry.titan_patch_size_lv0``), i.e. the per-slide
  value TITAN needs (a hard-coded 512 would be wrong for the 40x OV slides);
* all coordinates lie on the lattice (multiples of the step relative to the minimum, no tile outside the slide).

Writes ``manifests/cptac_v1_ext/geometry_check.csv`` and ``geometry_summary.json``.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline.numpy_store import preferred_path, read_array, read_metadata  # noqa: E402
from src.wsi_pipeline.patch_geometry import titan_patch_size_lv0  # noqa: E402

FIELDS = ("cohort", "slide_id", "status", "n_tiles", "mpp_x", "mag_bucket", "attr_patch_size_level0", "predicted_patch_size_level0",
          "empirical_lattice_step", "titan_patch_size_lv0_per_slide", "attr_equals_predicted", "attr_equals_empirical",
          "coords_on_lattice", "inside_slide", "fov_scale_error", "effective_mpp_um_per_px")


def coords_file(job_dir: Path, slide_id: str) -> Path | None:
    for ext in (".npyd", ".h5"):
        p = job_dir / f"{slide_id}_patches{ext}"
        if p.exists():
            return p
    return None


def read_coords(path: Path) -> tuple[np.ndarray, int | None]:
    p = preferred_path(path)
    if p.suffix == ".npyd":
        coords = np.asarray(read_array(p, "coords"), dtype=np.int64)
        meta = read_metadata(p)
        attr = meta.get("_hdf5_object_attrs", {}).get("coords", {}).get("patch_size_level0", meta.get("patch_size_level0"))
        return coords, (int(attr) if attr is not None else None)
    import h5py

    with h5py.File(p, "r") as f:
        attr = f["coords"].attrs.get("patch_size_level0", f.attrs.get("patch_size_level0"))
        return np.asarray(f["coords"][:], dtype=np.int64), (int(attr) if attr is not None else None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=Path(os.environ.get("EAF_WSI_ROOT", "")))
    ap.add_argument("--trident-dir", type=Path, default=None, help="default: <data-root>/datasets/downstream/wsi_level/cptac_v1_ext/artifacts/trident/20x_512px_0px_overlap/patches")
    args = ap.parse_args(argv)
    root = args.data_root
    if not str(root):
        raise SystemExit("set --data-root or $EAF_WSI_ROOT")
    tdir = args.trident_dir or root / "datasets/downstream/wsi_level/cptac_v1_ext/artifacts/trident/20x_512px_0px_overlap/patches"
    man = root / "manifests/cptac_v1_ext"
    with open(man / "slides_report.csv", newline="") as fh:
        rep = [r for r in csv.DictReader(fh) if r["status"] == "ok"]
    rows = []
    for r in rep:
        row = {k: "" for k in FIELDS}
        row.update(cohort=r["cohort"], slide_id=r["slide_id"], mpp_x=r["mpp_x"], mag_bucket=r["mag_bucket"],
                   predicted_patch_size_level0=int(float(r["patch_size_level0_attr"])), fov_scale_error=r["fov_scale_error"],
                   effective_mpp_um_per_px=r["effective_mpp_um_per_px"])
        f = coords_file(tdir, r["slide_id"])
        if f is None:
            rows.append({**row, "status": "no_coords"})
            continue
        coords, attr = read_coords(f)
        if len(coords) == 0:
            rows.append({**row, "status": "empty_coords", "n_tiles": 0})
            continue
        step = titan_patch_size_lv0(coords, default=-1)
        rel = coords - coords.min(axis=0)
        on_lattice = bool((rel % max(step, 1) == 0).all()) if step > 0 else True
        w, h = int(float(r["width"])), int(float(r["height"]))
        inside = bool((coords[:, 0] >= 0).all() and (coords[:, 1] >= 0).all() and (coords[:, 0] < w).all() and (coords[:, 1] < h).all())
        row.update(status="ok", n_tiles=len(coords), attr_patch_size_level0=attr if attr is not None else "",
                   empirical_lattice_step=step, titan_patch_size_lv0_per_slide=titan_patch_size_lv0(coords),
                   attr_equals_predicted=bool(attr == row["predicted_patch_size_level0"]),
                   attr_equals_empirical=bool(attr == step) if step > 0 else "n/a_single_row_or_col",
                   coords_on_lattice=on_lattice, inside_slide=inside)
        rows.append(row)
    with open(man / "geometry_check.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r["status"] == "ok"]
    summary = {
        "n_slides_verified_by_staging": len(rows), "n_with_coords": len(ok),
        "no_coords": [r["slide_id"] for r in rows if r["status"] == "no_coords"],
        "empty_coords": [r["slide_id"] for r in rows if r["status"] == "empty_coords"],
        "attr_mismatch_predicted": [r["slide_id"] for r in ok if not r["attr_equals_predicted"]],
        "attr_mismatch_empirical": [r["slide_id"] for r in ok if r["attr_equals_empirical"] is False],
        "off_lattice": [r["slide_id"] for r in ok if not r["coords_on_lattice"]],
        "outside_slide": [r["slide_id"] for r in ok if not r["inside_slide"]],
        "titan_patch_size_lv0_values": {str(k): int(sum(r["titan_patch_size_lv0_per_slide"] == k for r in ok))
                                        for k in sorted({r["titan_patch_size_lv0_per_slide"] for r in ok})},
        "n_tiles_total": int(sum(r["n_tiles"] for r in ok)),
        "by_cohort": {c: {"slides": sum(r["cohort"] == c for r in ok), "tiles": int(sum(r["n_tiles"] for r in ok if r["cohort"] == c)),
                          "min_tiles": int(min((r["n_tiles"] for r in ok if r["cohort"] == c), default=0)),
                          "max_tiles": int(max((r["n_tiles"] for r in ok if r["cohort"] == c), default=0))}
                      for c in sorted({r["cohort"] for r in rows})},
    }
    (man / "geometry_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    bad = summary["no_coords"] or summary["empty_coords"] or summary["attr_mismatch_predicted"] or summary["attr_mismatch_empirical"] or summary["off_lattice"] or summary["outside_slide"]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
