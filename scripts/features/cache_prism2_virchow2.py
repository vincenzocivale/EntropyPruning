#!/usr/bin/env python
"""Full + Tile-EAF Virchow2 CLS tile caches at PRISM2's geometry (224 px @ 0.5 mpp), ONE WSI read per tile.

Thin front end of scripts/features/cache_tile_dual.py (same code path, same per-slide/per-arm resume, writes
manifest.csv in both dirs) for one cohort cache key: needs scripts/features/make_prism2_coords.py first.
The Tile-EAF student is the frozen Virchow2 src02_keep15 (prune layer 2, keep 15%, LoRA) with its forecaster, both
sha256-verified against efficiency.py. After the run the Full/Tile-EAF one-to-one audit is written to
<full dir>/pairing_audit.json (src/wsi_pipeline/prism2_cache.py) and the exit code is non-zero if it fails.

    python scripts/ops/gpu_job.py --name prism2_cache_<key> --out-dir $EAF_WSI_ROOT/results/gpu_jobs/prism2_cache_<key> -- \
        python scripts/features/cache_prism2_virchow2.py --cache-key <key> [--max-slides 50]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.features import cache_tile_dual  # noqa: E402
from src.wsi_pipeline import prism2_cache as pc  # noqa: E402
from src.wsi_pipeline.efficiency import resolve_virchow2_eaf, verify_checkpoint  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-key", required=True)
    ap.add_argument("--data-root", type=Path, default=Path(os.environ.get("EAF_WSI_ROOT", "")))
    ap.add_argument("--ckpt-root", type=Path, default=None, help="root of checkpoints/frozen/virchow2 (default: --data-root)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-slides", type=int)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args(argv)

    base = args.data_root / "caches/tile_eaf" / args.cache_key
    coords = base / pc.FULL_DIR / "_coords"
    ck = resolve_virchow2_eaf(args.ckpt_root or args.data_root)
    for k in ("tile_eaf_checkpoint", "forecaster_checkpoint"):
        verify_checkpoint(Path(ck[k]), ck[f"{k}_sha256"])
    dual = ["--slides", str(coords / "slides.csv"), "--coords-registry", str(coords / "coords_registry.csv"),
            "--pruned-adapter-ckpt", ck["tile_eaf_checkpoint"], "--forecaster-ckpt", ck["forecaster_checkpoint"],
            "--thunder-model-name", "virchow2", "--full-dir", str(base / pc.FULL_DIR), "--pruned-dir", str(base / pc.EAF_DIR),
            "--patch-size", "224", "--stride", "224", "--input-mpp", "0.5", "--dataset", args.cache_key,
            "--device", args.device, "--batch-size", str(args.batch_size), "--num-workers", str(args.num_workers)]
    if args.max_slides:
        dual += ["--max-slides", str(args.max_slides)]
    sys.argv = ["cache_tile_dual.py", *dual]  # cache_tile_dual.main() parses sys.argv
    status = cache_tile_dual.main()
    audit = pc.pairing_audit(base / pc.FULL_DIR, base / pc.EAF_DIR)
    (base / pc.FULL_DIR / "pairing_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({k: v for k, v in audit.items() if k != "problems"}))
    return int(bool(status) or not audit["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
