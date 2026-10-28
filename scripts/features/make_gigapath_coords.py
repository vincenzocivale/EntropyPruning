#!/usr/bin/env python
"""CPU only: derive Prov-GigaPath's native tile grid (256 px @ 20x = 0.5 mpp) from existing TRIDENT coords.

Every TRIDENT 512 px @ 20x tissue tile is split exactly 2x2 into 256 px @ 20x sub-tiles, so the GigaPath
chain shares the SAME tissue mask as every CONCH/TITAN arm (no re-segmentation). Sub-tile order is per
parent tile (0,0), (h,0), (0,h), (h,h): spatially coherent, which matters for LongNet's position-dependent
dilated attention. The output ``<slide_id>_patches.npyd`` files carry ``coords`` + ``patch_size_level0``
(= parent // 2) and are read by ``OpenSlideCoordinateDataset`` exactly like TRIDENT ``*_patches.h5``. They
plug into ``eaf.py cache tile --slides ... --coords-registry <output>/coords_registry.csv``.

    python scripts/features/make_gigapath_coords.py --coords-registry <slide_id,path csv> --output-dir <dir>
    python scripts/features/make_gigapath_coords.py --manifest <slides.csv with coords_path> --output-dir <dir>

``--manifest`` mode also writes ``<dir>/manifest_2x2.csv``: the input manifest with ``coords_path`` pointing at the
2x2 files (for ``eaf.py cache tile --manifest`` and ``train_tile_eaf.py/distill_tile_encoder.py --manifest``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.wsi_pipeline.numpy_store import NumpyStoreWriter  # noqa: E402


def split_2x2(coords: np.ndarray, patch_size_level0: int) -> tuple[np.ndarray, int]:
    if int(patch_size_level0) % 2:
        raise ValueError(f"patch_size_level0={patch_size_level0} is not even; a 2x2 split would be inexact")
    h = int(patch_size_level0) // 2
    off = np.array([[0, 0], [h, 0], [0, h], [h, h]], dtype=np.int64)
    return (np.asarray(coords, np.int64)[:, None, :2] + off[None]).reshape(-1, 2), h


def read_trident(path: Path) -> tuple[np.ndarray, int]:
    import h5py

    with h5py.File(path, "r") as handle:
        coords = np.asarray(handle["coords"][:], dtype=np.int64)
        size = handle["coords"].attrs.get("patch_size_level0", handle.attrs.get("patch_size_level0"))
    if size is None:
        raise KeyError(f"{path}: no patch_size_level0 attribute")
    return coords, int(size)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--coords-registry", type=Path, help="CSV slide_id,path (TRIDENT *_patches.h5)")
    src.add_argument("--manifest", type=Path, help="SlideRecord CSV with slide_id + coords_path (e.g. HISTAI slides.csv)")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-slides", type=int)
    args = ap.parse_args()
    manifest = None
    if args.manifest is not None:
        manifest = pd.read_csv(args.manifest)
        table = manifest.rename(columns={"coords_path": "path"})[["slide_id", "path"]]
    else:
        table = pd.read_csv(args.coords_registry)
    if args.max_slides:
        table = table.head(args.max_slides)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in table.itertuples(index=False):
        coords, size = read_trident(Path(row.path))
        sub, h = split_2x2(coords, size)
        out = args.output_dir / f"{row.slide_id}_patches.npyd"
        with NumpyStoreWriter(out, {"patch_size_level0": h, "read_from_pyramid": False,
                                    "derived_from": str(row.path), "trident_patch_size_level0": size,
                                    "geometry": "gigapath_native_2x2_of_trident_512px@20x"}, replace=True) as store:
            store.write("coords", sub)
        rows.append({"slide_id": row.slide_id, "path": str(out), "n_tiles": len(sub), "patch_size_level0": h})
    pd.DataFrame(rows).to_csv(args.output_dir / "coords_registry.csv", index=False)
    if manifest is not None:
        new_paths = {r["slide_id"]: r["path"] for r in rows}
        derived = manifest[manifest["slide_id"].isin(new_paths)].copy()
        derived["coords_path"] = derived["slide_id"].map(new_paths)
        derived.to_csv(args.output_dir / "manifest_2x2.csv", index=False)
    print(f"{len(rows)} slides, {sum(r['n_tiles'] for r in rows)} GigaPath tiles -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
