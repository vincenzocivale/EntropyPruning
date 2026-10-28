#!/usr/bin/env python
"""Export the tiles WSI-EAF actually keeps (frozen eaf_final student), for the tumour-retention analysis.

Runs ``PrunedLoRATitanEncoder.encode_with_selection`` (the retained input-row indices recorded inside the pruned
forward, never recomputed from forecaster scores) on the Tile-EAF cache of one dataset key and writes, per slide,
``caches/wsi_eaf/<key>/<wsi variant>__selection/<slide>.npz`` with
  kept_idx      (k,) int   rows of the Tile-EAF tile cache (= rows of the Full cache: coords are verified identical)
  n_tiles, psl0, cosine_to_cache (cosine of this forward's embedding to the cached WSI-EAF embedding, a sanity check)
Checkpoints are verified against configs/registry/representations.toml first. Resumable. GPU through gpu_job.py.

  python scripts/ops/gpu_job.py --name weaf_sel_c16 --out-dir $EAF_WSI_ROOT/results/gpu_jobs/<new> -- \
     python scripts/features/export_wsi_eaf_selection.py --dataset-key camelyon16_v1 --device cuda:0
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.wsi.layout import StoreLayout  # noqa: E402
from src.wsi_pipeline.efficiency import verify_checkpoint  # noqa: E402
from src.wsi_pipeline.numpy_store import preferred_path, read_array  # noqa: E402


def _exporter():
    spec = importlib.util.spec_from_file_location("_weaf_export", REPO_ROOT / "scripts/features/export_wsi_eaf_embeddings.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-key", required=True)
    ap.add_argument("--variant", default="eaf_final")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--hf-token", default=None)
    a = ap.parse_args(argv)
    ex = _exporter()
    root = Path(StoreLayout.from_root().root)
    rep = ex.resolve_representation(a.variant)
    tile_root = root / "caches/tile_eaf" / a.dataset_key / f"conch_v15__pruned_{rep['tile_eaf_variant_id']}"
    full_tile_root = root / "caches/tile_eaf" / a.dataset_key / "conch_v15"
    cached = root / "caches/wsi_eaf" / a.dataset_key / rep["wsi_eaf_variant_id"]
    out = root / "caches/wsi_eaf" / a.dataset_key / f"{rep['wsi_eaf_variant_id']}__selection"
    ckpt, tile_ckpt = root / rep["wsi_eaf_checkpoint"], root / rep["tile_eaf_checkpoint"]
    verify_checkpoint(tile_ckpt, rep["tile_eaf_checkpoint_sha256"])
    sha = verify_checkpoint(ckpt, rep["wsi_eaf_checkpoint_sha256"])
    import torch

    from src.evaluation.checkpoints import _load_pruned_titan

    if str(a.device).startswith("cuda"):
        from src.wsi_pipeline.gpu_lock import guard_current_process_for_cuda

        print("gpu guard:", guard_current_process_for_cuda(), flush=True)
    device = torch.device(a.device)
    student, meta = _load_pruned_titan(ckpt, device=device, hf_token=a.hf_token)
    student.eval()
    out.mkdir(parents=True, exist_ok=True)
    slides = sorted(p.name[: -len(".npyd")] for p in tile_root.glob("*.npyd"))[: a.limit or None]
    rows, t0 = [], time.time()
    for i, sid in enumerate(slides):
        dst = out / f"{sid}.npz"
        if dst.exists():
            continue
        src = preferred_path(tile_root / f"{sid}.npyd")
        tiles, coords = read_array(src, "tile_embeddings"), read_array(src, "coords")
        fsrc = preferred_path(full_tile_root / f"{sid}.npyd")
        if fsrc.exists() and not np.array_equal(read_array(fsrc, "coords"), coords):
            raise RuntimeError(f"{sid}: Full and Tile-EAF cache coords differ; kept_idx would be ambiguous")
        try:
            emb, idx = student.encode_with_selection(torch.from_numpy(tiles).float().to(device),
                                                     torch.from_numpy(coords).long().to(device))
        except (ValueError, IndexError) as exc:
            rows.append({"slide_id": sid, "status": "skipped", "reason": f"{type(exc).__name__}: {exc}"})
            continue
        emb = emb.float().cpu().numpy().reshape(-1)
        idx = np.sort(idx.detach().cpu().numpy().astype(np.int64))
        cos = float("nan")
        cp = cached / f"{sid}.npyd" / "slide_embedding.npy"
        if cp.exists():
            c = np.load(cp).astype(np.float64).reshape(-1)
            cos = float(emb @ c / (np.linalg.norm(emb) * np.linalg.norm(c) + 1e-12))
        psl0 = int(student.psl0_for(torch.from_numpy(coords)))
        tmp = out / f".{sid}.tmp.npz"
        np.savez(tmp, kept_idx=idx, n_tiles=np.int64(len(tiles)), psl0=np.int64(psl0), cosine_to_cache=np.float64(cos))
        tmp.rename(dst)
        rows.append({"slide_id": sid, "status": "complete", "n_tiles": int(len(tiles)), "n_kept": int(len(idx)),
                     "psl0": psl0, "cosine_to_cache": cos})
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(slides)} ({time.time() - t0:.0f}s)", flush=True)
    prov = {"dataset_key": a.dataset_key, "variant": rep["variant"], "wsi_checkpoint_sha256": sha,
            "student_meta": meta, "tile_root": str(tile_root), "n_slides": len(slides), "this_run": rows,
            "finished_utc": time.strftime("%FT%TZ", time.gmtime())}
    (out / f"provenance_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(prov, indent=2, default=str))
    bad = [r for r in rows if r["status"] == "complete" and np.isfinite(r["cosine_to_cache"]) and r["cosine_to_cache"] < 0.99]
    print(json.dumps({"n_new": sum(r["status"] == "complete" for r in rows), "n_skipped": sum(r["status"] == "skipped" for r in rows),
                      "n_low_cosine": len(bad)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
