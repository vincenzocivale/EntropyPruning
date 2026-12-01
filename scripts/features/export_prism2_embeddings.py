#!/usr/bin/env python
"""Frozen PRISM2 slide embeddings (base embedding, 2560-d) from the Virchow2 Full / Tile-EAF tile caches.

For every slide of caches/tile_eaf/<cache_key>/{virchow2@224px_0.5mpp, virchow2__pruned_src02_keep15@224px_0.5mpp}
(scripts/features/cache_tile_dual.py), run `Prism2SlideEncoder.get_base_embedding` (src/models/wsi/prism2_encoder.py,
shard 1/4 of paige-ai/Prism2 only) and write one `eaf.wsi.fm_output.v1` record per slide, the layout of the TITAN and
baseline slide embeddings (docs/wsi_artifact_layout.md E):

  caches/wsi_eaf/<out-cache-key>/prism2__virchow2_full/<slide>.npyd            (+ provenance.json)
  caches/wsi_eaf/<out-cache-key>/prism2__virchow2_eaf_src02_keep15/<slide>.npyd

Flat directories, resume-safe (complete slides are skipped). Evaluate with the evaluators' override flags, Full in
the Full slot and Tile-EAF in the EAF slot, one `<dataset>=<dir>` per dataset as in docs/wsi_baselines.md (exact
commands: docs/prism2.md). The evaluators label the Tile-EAF slot `eaf_keep15`; the override is in the run provenance.

--lora-ckpt <best.pt of scripts/training/distill_prism2_lora.py>: the Tile-EAF arm only, through PRISM2 + LoRA, written to
  caches/wsi_eaf/<out-cache-key>/prism2lora__virchow2_eaf_src02_keep15 (same record format; evaluate with the EAF-slot override).

GPU: bf16 autocast as in the PRISM2 model card; one slide per forward (no padding, no mask).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline import prism2_cache as pc  # noqa: E402
from src.wsi_pipeline.io import WSIOutputRecord, output_is_complete, write_wsi_output_record  # noqa: E402
from src.wsi_pipeline.numpy_store import read_array  # noqa: E402

SCHEMA = "eaf.wsi.fm_output.v1"
REP_LORA = "prism2lora__virchow2_eaf_src02_keep15"
ARMS = {"full": (pc.FULL_DIR, pc.REP_FULL), "eaf": (pc.EAF_DIR, pc.REP_EAF)}


def embed_slide(encoder, tiles: np.ndarray, device, autocast: bool) -> np.ndarray:
    """(N, 1280) fp16 Virchow2 CLS tokens -> (2560,) float32 base embedding."""
    import torch

    x = torch.from_numpy(tiles).float().to(device)[None]
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast):
        return encoder.get_base_embedding(x).float().cpu().numpy().reshape(-1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-key", required=True)
    ap.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=["full", "eaf"])
    ap.add_argument("--data-root", type=Path, default=Path(os.environ.get("EAF_WSI_ROOT", "")))
    ap.add_argument("--out-cache-key", default=None, help="default = --cache-key (use smoke_* for tests)")
    ap.add_argument("--snapshot", default=None, help="PRISM2 HF snapshot dir (default: pinned revision in the HF cache)")
    ap.add_argument("--lora-ckpt", type=Path, default=None, help="LoRA-PRISM2 checkpoint; implies --arms eaf, slot prism2lora__...")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N slides")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.lora_ckpt:
        args.arms = ["eaf"]
        ARMS["eaf"] = (pc.EAF_DIR, REP_LORA)
    tiles_base = args.data_root / "caches/tile_eaf" / args.cache_key
    out_base = args.data_root / "caches/wsi_eaf" / (args.out_cache_key or args.cache_key)
    audit = pc.pairing_audit(tiles_base / pc.FULL_DIR, tiles_base / pc.EAF_DIR)
    print(json.dumps({k: v for k, v in audit.items() if k != "problems"}), flush=True)
    if not audit["ok"]:
        print("error: Full / Tile-EAF caches are not a one-to-one pair:", *audit["problems"][:10], sep="\n  ", file=sys.stderr)
        return 2
    sids = sorted(p.name.removesuffix(".npyd") for p in (tiles_base / pc.FULL_DIR).glob("*.npyd"))[: args.limit or None]
    if args.dry_run:
        print(json.dumps({"slides": len(sids), "out_base": str(out_base), "reps": [ARMS[a][1] for a in args.arms]}))
        return 0

    import torch

    from src.models.wsi.prism2_encoder import PRISM2_REVISION, find_snapshot, load_prism2_slide_encoder

    if args.device.startswith("cuda"):
        from src.wsi_pipeline.gpu_lock import guard_current_process_for_cuda

        print("gpu guard:", guard_current_process_for_cuda(), flush=True)
    device = torch.device(args.device)
    encoder = load_prism2_slide_encoder(args.snapshot, device=device)
    if args.lora_ckpt:
        from src.models.wsi.prism2_lora import apply_lora, load_lora_state_dict

        ck = torch.load(args.lora_ckpt, map_location="cpu")
        a = ck["args"]
        apply_lora(encoder, int(a["lora_r"]), float(a["lora_alpha"]), 0.0).to(device)
        load_lora_state_dict(encoder, ck["lora"])
        encoder.eval()
    started = time.strftime("%FT%TZ", time.gmtime())
    for arm in args.arms:
        sub, rep = ARMS[arm]
        out = out_base / rep
        out.mkdir(parents=True, exist_ok=True)
        (out / "provenance.json").write_text(json.dumps({
            "representation_id": rep, "arm": arm, "slide_encoder": ("paige-ai/Prism2 image_resampler + LoRA distilled toward Full PRISM2 (%s, epoch %s)" % (args.lora_ckpt, ck["epoch"]))
            if args.lora_ckpt else "paige-ai/Prism2 image_resampler (frozen, no fine-tuning)",
            "revision": PRISM2_REVISION, "snapshot": str(find_snapshot(args.snapshot)),
            "embedding": "get_base_embedding = image_resampler(...)['contrastive'][:, 0], 2560-d",
            "attention_kernel": "torch SDPA, one slide per forward (exact stand-in for flash_attn_varlen_func)",
            "precision": "bf16 autocast on CUDA, fp32 on CPU", "tile_cache": str(tiles_base / sub),
            "tile_geometry": "224 px @ 0.5 mpp foreground tiles (make_prism2_coords.py), Virchow2 CLS 1280-d",
            "cache_key": args.cache_key, "started": started, "pairing_audit": {k: v for k, v in audit.items() if k != "problems"},
        }, indent=2))
        t0, done = time.time(), 0
        for i, sid in enumerate(sids):
            path = out / f"{sid}.npyd"
            if output_is_complete(path, SCHEMA):
                continue
            src = tiles_base / sub / f"{sid}.npyd"
            tiles = read_array(src, "tile_embeddings")
            emb = embed_slide(encoder, tiles, device, autocast=device.type == "cuda")
            if emb.shape != (2560,) or not np.isfinite(emb).all():
                raise RuntimeError(f"bad embedding for {rep}/{sid}: {emb.shape}")
            write_wsi_output_record(path, WSIOutputRecord(
                slide_id=sid, slide_embedding=emb, coords=read_array(src, "coords"),
                metadata={"complete": True, "schema": SCHEMA, "representation": rep, "n_tiles": int(len(tiles)),
                          "wsi_model": "paige-ai/Prism2", "source_tile_cache": str(src)}), storage_dtype="float32")
            done += 1
            if done % 25 == 0 or i + 1 == len(sids):
                print(f"{arm} slide {i + 1}/{len(sids)} ({time.time() - t0:.0f}s)", flush=True)
        print(f"{arm}: {done} written, {len(sids) - done} already complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
