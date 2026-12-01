#!/usr/bin/env python
"""CPU only: PRISM2's tile grid (224 px @ 0.5 mpp, foreground tiles) derived from the existing TRIDENT coords.

PRISM2 (paige-ai/Prism2 model card) takes Virchow2 CLS tokens of 224x224 tiles at 20x = 0.5 mpp with background
removed; it prescribes no grid or segmentation. We keep the TRIDENT tissue mask that every other EAF arm uses
(TRIDENT 512 px @ 20x tiles, `patch_size_level0` = S level-0 px) and lay a 224 px @ 0.5 mpp lattice over it:

* lattice step s = S * 224 / 512 level-0 px (float; cell k starts at origin + round(k * s)), origin = the minimum
  TRIDENT coordinate, tile footprint `patch_size_level0` = round(s);
* a cell is kept iff its CENTRE lies inside a TRIDENT tissue tile (`derive_224_grid`), so the grid covers the TRIDENT
  tissue area with non-overlapping 224 px tiles (about 5.2x the number of 512 px tiles).

Deviations (documented, deliberate): a TRIDENT 512 px tile is a tissue tile by TRIDENT's threshold, so some of its
224 px cells can be mostly background (as for the 2x2 GigaPath split); cells at the very slide border may extend past
the image (OpenSlide pads them). Tiles are read from the coarsest pyramid level whose downsample is <= footprint/224,
bicubic to 224 (`--level0` reads level 0 like the CONCH caches); both arms read the same pixels.

Output, under $EAF_WSI_ROOT/caches/tile_eaf/<cache_key>/virchow2@224px_0.5mpp/_coords/:
  <slide_id>.npyd        coords + patch_size_level0 + read_from_pyramid (OpenSlideCoordinateDataset format)
  coords_registry.csv    slide_id,path,n_tiles,n_tiles_trident,patch_size_level0   (cache_tile_dual.py --coords-registry)
  slides.csv             slide_id,case_id,wsi_path                                  (cache_tile_dual.py --slides)

    python scripts/features/make_prism2_coords.py --cache-key valentino_v1 [--dry-run]   # paths default per cohort
    python scripts/features/make_prism2_coords.py --cache-key prism2_histai_lora --slide-list <csv> [--dry-run]
        # per-slide paths (HISTAI: one TRIDENT dir per subset); csv columns slide_id, raw_path, coords_path
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline.numpy_store import NumpyStoreWriter  # noqa: E402

TILE_PX, TRIDENT_PX = 224, 512
WSI_EXTS = (".svs", ".ndpi", ".tif", ".tiff", ".mrxs", ".scn", ".vms", ".bif", ".czi", ".dcm")  # as cache_lowres_tiles.py
GRID_DIRNAME = "virchow2@224px_0.5mpp"
#: WSI dir per cohort cache key, relative to <data-root>/datasets/downstream/wsi_level/ (TRIDENT's own `wsi_source`)
COHORT_WSI = {"bracs_v1": "bracs_v1/histoimage.na.icar.cnr.it/BRACS_WSI", "mut_het_rcc_v1": "mut_het_rcc_v1/wsi",
              "ucla_lung_v1": "ucla_lung_v1/wsi", "valentino_v1": "valentino_v1/wsi/VALENTINO",
              "valentino_braf_v1": "valentino_v1/wsi", "surgen_v1": "surgen_v1/wsi/SR386_WSIs",
              "cptac_v1_ext": "cptac_v1_ext/wsi_stage"}


def derive_224_grid(coords: np.ndarray, size_l0: int) -> tuple[np.ndarray, int]:
    """TRIDENT (x, y) top-left corners of S-px tiles -> (224 px @ 0.5 mpp corners sorted by (y, x), their level-0 size)."""
    coords = np.asarray(coords, np.int64)[:, :2]
    s = size_l0 * TILE_PX / TRIDENT_PX
    origin = coords.min(0)
    idx = (coords - origin) // size_l0  # TRIDENT lattice index; tiles are S-aligned from the minimum corner
    if np.any((coords - origin) % size_l0):
        raise ValueError("TRIDENT coords are not on a common S-lattice; cannot derive the 224 px grid exactly")
    occ = np.zeros(idx.max(0) + 1, bool)
    occ[idx[:, 0], idx[:, 1]] = True
    n = np.ceil((np.array(occ.shape) * size_l0) / s).astype(int)  # cells needed to span the lattice
    centre = (np.arange(n.max()) + 0.5) * s
    tile = (centre // size_l0).astype(int)  # TRIDENT tile index containing each cell centre (per axis)
    ci, cj = np.meshgrid(np.arange(n[0]), np.arange(n[1]), indexing="ij")
    ok = (tile[ci] < occ.shape[0]) & (tile[cj] < occ.shape[1])
    keep = np.zeros_like(ok)
    keep[ok] = occ[tile[ci][ok], tile[cj][ok]]
    cells = np.argwhere(keep)
    out = origin + np.rint(cells * s).astype(np.int64)
    out = out[np.lexsort((out[:, 0], out[:, 1]))]
    return out, int(round(s))


def read_trident(path: Path) -> tuple[np.ndarray, int]:
    import h5py

    with h5py.File(path, "r") as f:
        size = f["coords"].attrs.get("patch_size_level0", f.attrs.get("patch_size_level0"))
        if size is None:
            raise KeyError(f"{path}: no patch_size_level0 attribute")
        return np.asarray(f["coords"][:], np.int64), int(size)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-key", required=True)
    ap.add_argument("--wsi-dir", type=Path, default=None, help="searched recursively for <slide_id>.<ext> (default: COHORT_WSI)")
    ap.add_argument("--trident-dir", type=Path, default=None, help="TRIDENT 20x_512px *_patches.h5 dir (default: the cohort's)")
    ap.add_argument("--slide-ids-from", type=Path, default=None,
                    help="restrict to the slides of a tile cache dir (<slide_id>.npyd); default: the cohort's conch_v15 cache "
                         "(= the slides the Full/EAF TITAN benchmarks use)")
    ap.add_argument("--slide-list", type=Path, default=None,
                    help="csv slide_id,raw_path,coords_path: WSI and TRIDENT *_patches.h5 per slide (overrides the three dir options)")
    ap.add_argument("--data-root", type=Path, default=Path(os.environ.get("EAF_WSI_ROOT", "")))
    ap.add_argument("--level0", action="store_true", help="read level 0 + bicubic (default: coarsest sufficient pyramid level)")
    ap.add_argument("--max-slides", type=int)
    ap.add_argument("--dry-run", action="store_true", help="count tiles only, write nothing")
    args = ap.parse_args(argv)

    if args.slide_list is not None:
        sl = pd.read_csv(args.slide_list)
        wsi_by_id = dict(zip(sl.slide_id, map(Path, sl.raw_path)))
        trident_of = dict(zip(sl.slide_id, map(Path, sl.coords_path)))
        missing_wsi = [s for s in sl.slide_id if not (wsi_by_id[s].is_file() and trident_of[s].is_file())]
        ids = [s for s in sl.slide_id if s not in set(missing_wsi)][: args.max_slides]
    else:
        wl = args.data_root / "datasets/downstream/wsi_level"
        args.wsi_dir = args.wsi_dir or wl / COHORT_WSI[args.cache_key]
        args.trident_dir = args.trident_dir or wl / args.cache_key / "artifacts/trident/20x_512px_0px_overlap/patches"
        args.slide_ids_from = args.slide_ids_from or args.data_root / "caches/tile_eaf" / args.cache_key / "conch_v15"
        wsi_by_id = {p.stem: p for p in args.wsi_dir.rglob("*") if p.suffix.lower() in WSI_EXTS}
        ids = sorted(p.name[: -len("_patches.h5")] for p in args.trident_dir.glob("*_patches.h5"))
        if args.slide_ids_from:
            keep = {p.name.removesuffix(".npyd") for p in args.slide_ids_from.glob("*.npyd")}
            ids = [s for s in ids if s in keep]
        missing_wsi = [s for s in ids if s not in wsi_by_id]
        ids = [s for s in ids if s in wsi_by_id][: args.max_slides]
        trident_of = {s: args.trident_dir / f"{s}_patches.h5" for s in ids}
    if not ids:
        raise SystemExit("no slide matched between --trident-dir, --wsi-dir and --slide-ids-from")
    out_dir = args.data_root / "caches/tile_eaf" / args.cache_key / GRID_DIRNAME / "_coords"
    rows = []
    for sid in ids:
        coords, size = read_trident(trident_of[sid])
        grid, ps = derive_224_grid(coords, size)
        path = out_dir / f"{sid}.npyd"
        if not args.dry_run:
            with NumpyStoreWriter(path, {"patch_size_level0": ps, "read_from_pyramid": not args.level0, "slide_id": sid,
                                         "trident_patch_size_level0": size, "derived_from": str(trident_of[sid]),
                                         "geometry": "224px@0.5mpp lattice over TRIDENT 512px@20x tissue tiles (cell centre in tile)"},
                                  replace=True) as store:
                store.write("coords", grid)
        rows.append({"slide_id": sid, "path": str(path), "n_tiles": len(grid), "n_tiles_trident": len(coords),
                     "patch_size_level0": ps, "trident_patch_size_level0": size})
    table = pd.DataFrame(rows)
    print(f"{args.cache_key}: {len(table)} slides ({len(missing_wsi)} without WSI skipped), "
          f"{int(table.n_tiles.sum())} tiles at 224 px (TRIDENT 512 px: {int(table.n_tiles_trident.sum())}), "
          f"median {int(table.n_tiles.median())}, max {int(table.n_tiles.max())} per slide")
    if not args.dry_run:
        table.drop(columns="trident_patch_size_level0").to_csv(out_dir / "coords_registry.csv", index=False)
        pd.DataFrame({"slide_id": ids, "case_id": ids, "wsi_path": [str(wsi_by_id[s]) for s in ids]}).to_csv(
            out_dir / "slides.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
