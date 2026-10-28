#!/usr/bin/env python
"""Single-pass FF + EE tile caches (src/wsi_pipeline/dual_tile_cache.py): one WSI read, two forwards.

Produces the same two caches as running
  eaf.py cache tile --encoder <model_name>              --output-dir <full-dir>
  eaf.py cache tile --pruned-adapter-ckpt <ckpt>        --output-dir <pruned-dir>
(same cache_ids; per-arm resume), but reads each tile region once. Intended for downstream cohorts.

  python scripts/features/cache_tile_dual.py --slides <slide_id,wsi_path csv> --coords-registry <2x2 coords csv> \
      --pruned-adapter-ckpt <tile distill best.pt> --full-dir <...>/provgigapath_2x2 \
      --pruned-dir <...>/provgigapath_2x2__pruned_src02_keep15 --patch-size 256 --stride 256 --dataset <name>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.wsi_pipeline.dual_tile_cache import DualCacheConfig, DualTileTeacher, cache_many_slides_dual  # noqa: E402
from src.wsi_pipeline.model_adapters import PrunedLoRATileTeacherAdapter  # noqa: E402
from src.wsi_pipeline.registry import load_slides, write_manifest  # noqa: E402
from src.wsi_pipeline.tile_cache_pipeline import TileCacheItem  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slides", type=Path, required=True)
    ap.add_argument("--coords-registry", type=Path, required=True)
    ap.add_argument("--pruned-adapter-ckpt", type=Path, required=True)
    ap.add_argument("--thunder-model-name", default=None)
    ap.add_argument("--forecaster-ckpt", type=Path, default=None)
    ap.add_argument("--full-dir", type=Path, required=True)
    ap.add_argument("--pruned-dir", type=Path, required=True)
    ap.add_argument("--early-layer", type=int, default=2)
    ap.add_argument("--input-mag", type=int, default=20)
    ap.add_argument("--patch-size", type=int, default=512)
    ap.add_argument("--stride", type=int, default=512)
    ap.add_argument("--input-mpp", type=float, default=0.5)
    ap.add_argument("--storage-dtype", choices=("float16", "float32"), default="float16")
    ap.add_argument("--dataset", default="unknown")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--prefetch-factor", type=int, default=2)
    ap.add_argument("--openslide-cache-mib", type=int, default=0)
    ap.add_argument("--compression", choices=("lzf", "gzip", "none"), default="lzf")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max-slides", type=int)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    adapter = PrunedLoRATileTeacherAdapter(pruned_adapter_ckpt=args.pruned_adapter_ckpt, forecaster_ckpt=args.forecaster_ckpt,
                                           thunder_model_name=args.thunder_model_name, device=device)
    dual = DualTileTeacher.from_pruned_adapter(adapter)
    full_spec, pruned_spec = dual.specs(early_layer=args.early_layer, input_mag=args.input_mag, patch_size=args.patch_size,
                                        stride=args.stride, input_mpp=args.input_mpp, dtype=args.storage_dtype,
                                        dataset=args.dataset)
    slides = {entry.slide_id: entry for entry in load_slides(args.slides)}
    items = []
    for row in pd.read_csv(args.coords_registry).to_dict("records"):
        entry = slides.get(str(row["slide_id"]))
        if entry is None:
            continue
        coords = Path(str(row["path"]))
        coords = coords if coords.is_absolute() else (args.coords_registry.parent / coords).resolve()
        items.append(TileCacheItem(slide_id=entry.slide_id, case_id=entry.case_id or entry.slide_id,
                                   wsi_path=entry.wsi_path, coords_path=coords))
    items = items[: args.max_slides]
    if not items:
        raise SystemExit("No slide matched between --slides and --coords-registry")
    for d in (args.full_dir, args.pruned_dir):
        d.mkdir(parents=True, exist_ok=True)
    config = DualCacheConfig(full_dir=args.full_dir, pruned_dir=args.pruned_dir, batch_size=args.batch_size,
                             num_workers=args.num_workers, prefetch_factor=args.prefetch_factor, device=str(device),
                             compression=None if args.compression == "none" else args.compression,
                             overwrite=args.overwrite, openslide_cache_bytes=args.openslide_cache_mib * 2**20)
    print(json.dumps({"full_cache_id": full_spec.cache_id, "pruned_cache_id": pruned_spec.cache_id, "n_slides": len(items)}))
    rows = cache_many_slides_dual(items, dual=dual, full_spec=full_spec, pruned_spec=pruned_spec, config=config)
    for d in (args.full_dir, args.pruned_dir):
        write_manifest(rows, d / "manifest.csv")
    errors = [r for r in rows if r.get("status") == "error"]
    print(f"slides={len(rows)} errors={len(errors)}")
    for r in errors[:10]:
        print(f"  ERROR {r['slide_id']}: {r['error']}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
