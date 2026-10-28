#!/usr/bin/env python
"""Prov-GigaPath slide-encoder caches for WSI-EAF (full teacher AND student-source), eaf.wsi.fm_output.v1.

Thin GigaPath twin of ``scripts/features/cache_wsi_teacher.py --model titan``. It reuses that script's
``extract_one``, so the reader, validation and writer are the same, and swaps in
``GigaPathAttentionAdapter``. One LongNet forward per slide writes:
``slide_embedding`` [1,768], ``attention/global_to_tiles_mass_share`` [1,16,N] (canonical WSI-EAF target:
dense-equivalent final-layer CLS attention), ``attention/global_to_tiles_dilated_effective`` [1,16,N] and
``auxiliary/hidden_layer_{L:03d}`` [N,768] for each ``--hidden-layer``.

Run it twice, like the TITAN chain:
  full teacher  : --tile-cache-dir <full GigaPath tile cache>    (targets; --hidden-layer optional)
  student source: --tile-cache-dir <pruned GigaPath tile cache>  --hidden-layer 1   (forecaster input)

The tile cache must be on GigaPath's native grid (256 px @ 20x; ``make_gigapath_coords.py``).
``--patch-size-level0`` defaults to each slide's lattice step, i.e. the level-0 size of ONE GigaPath tile.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import torch
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline.registry import write_manifest  # noqa: E402
from src.wsi_pipeline.wsi_models.gigapath_attention import (  # noqa: E402
    GIGAPATH_HF_REVISION,
    GigaPathAttentionAdapter,
    GigaPathEAFAdapter,
)


def _extract_one():
    spec = importlib.util.spec_from_file_location("_cache_wsi_teacher", REPO_ROOT / "scripts/features/cache_wsi_teacher.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.extract_one


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tile-cache-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--hidden-layer", type=int, action="append", default=[])
    ap.add_argument("--eaf-checkpoint", default=None,
                    help="EE arm: distill_wsi_gigapath.py best.pt -> pruned+LoRA slide embeddings (+ kept_index) instead")
    ap.add_argument("--readout", choices=("encoder_out", "last_layer_embed"), default="encoder_out")
    ap.add_argument("--revision", default=GIGAPATH_HF_REVISION)
    ap.add_argument("--slide-encoder-path", default=None, help="local slide_encoder.pth (default: pinned HF cache)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--storage-dtype", choices=("float16", "float32"), default="float16")
    ap.add_argument("--compression", choices=("lzf", "gzip", "none"), default="lzf")
    ap.add_argument("--patch-size-level0", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max-slides", type=int)
    args = ap.parse_args()

    paths = {p.stem: p for p in args.tile_cache_dir.glob("*.h5")}
    paths.update({p.stem: p for p in args.tile_cache_dir.glob("*.npyd")})
    paths = sorted(paths.values())[: args.max_slides]
    if not paths:
        raise SystemExit(f"No tile-cache files found in {args.tile_cache_dir}")
    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    if args.eaf_checkpoint:
        adapter = GigaPathEAFAdapter(checkpoint=args.eaf_checkpoint, path=args.slide_encoder_path,
                                     revision=args.revision).to(device).eval()
    else:
        adapter = GigaPathAttentionAdapter(path=args.slide_encoder_path, revision=args.revision,
                                           hidden_layers=tuple(args.hidden_layer), readout=args.readout).to(device).eval()
    extract_one = _extract_one()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in tqdm(paths, desc="prov-gigapath: WSI extraction", unit="slide"):
        try:
            rows.append(extract_one(
                path, model=adapter, output_dir=args.output_dir, device=device, storage_dtype=args.storage_dtype,
                compression=None if args.compression == "none" else args.compression,
                patch_size_level0=args.patch_size_level0, overwrite=args.overwrite, max_full_attention_tiles=2048,
            ))
        except Exception as exc:  # noqa: BLE001 - record and continue, same as cache_wsi_teacher.py
            rows.append({"slide_id": path.stem, "status": "error", "error": repr(exc)})
    write_manifest(rows, args.output_dir / "manifest.csv")
    errors = [r for r in rows if r.get("status") == "error"]
    print(f"complete={len(rows) - len(errors)} errors={len(errors)} manifest={args.output_dir / 'manifest.csv'}")
    for row in errors[:10]:
        print(f"  ERROR {row['slide_id']}: {row['error']}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
