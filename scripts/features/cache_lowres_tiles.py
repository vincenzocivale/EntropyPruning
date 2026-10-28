#!/usr/bin/env python
"""EAGLE selector caches for the wsi_baselines_v1 `eagle` arm: CTransPath@2MPP tiles + CHIEF scores;
and the native 0.5-MPP-grid tile caches of GigaPath-Flash (--encoder gigapath_flash) and of TC-SSA's UNI v1
(--encoder uni), both --target-mpp 0.5.

Writes, under $EAF_WSI_ROOT/caches/tile_eaf/<cache_key>/:

  <encoder>@<mpp>mpp/<slide>.npyd            same tile-cache format as `scripts/eaf.py cache tile`
                                             (coords, final_attention, tile_embeddings; built by the SAME
                                             tile_cache_pipeline.cache_many_slides code path)
  <encoder>@<mpp>mpp/_coords/<slide>.npyd    the low-res coords registry it was built from
                                             (coords + patch_size_level0 + read_from_pyramid=true)
  <method>_scores@2mpp/<slide>.npyd          --scores: coords.npy + selection_scores.npy + metadata.json (scorer id)
  <encoder>@<mpp>mpp/provenance.json

Grid: STAMP-Benchmark 2 MPP / 224-px grid over the whole slide + Canny background rejection
(baseline_encoders.stamp_grid / canny_rejected), exactly as EAGLE's README prescribes.

Scores (--scores): eagle = CHIEF attention_raw on ctranspath@2mpp (needs gated CHIEF weights).

GigaPath-Flash grid: every TRIDENT 512 px @ 20x tissue tile split exactly 2x2 into 256 px @ 0.5 MPP tiles
(baseline_external.split_2x2; same tissue mask as every other arm), read at level 0 like the CONCH caches, bicubic to
256 px, official transform (Resize 256, CenterCrop 224, ImageNet norm), 384-d CLS -> gigapath_flash@0.5mpp/.
UNI (TC-SSA's MIL features): same 256 px @ 0.5 MPP grid, ABMILX/UNI transform (Resize 224, ImageNet norm), 1024-d CLS
-> uni@0.5mpp/ (baseline_external.REFERENCES["uni"]).

    python scripts/ops/gpu_job.py --name gpf_ucla --out-dir $EAF_WSI_ROOT/results/gpu_jobs/gpf_ucla -- \
      python scripts/features/cache_lowres_tiles.py --cache-key ucla_lung_v1 --encoder gigapath_flash --target-mpp 0.5 \
        --wsi-dir <wsi_dir> --trident-dir <trident_patches_dir>

    python scripts/ops/gpu_job.py --name tcssa_uni_ucla --out-dir $EAF_WSI_ROOT/results/gpu_jobs/tcssa_uni_ucla -- \
      python scripts/features/cache_lowres_tiles.py --cache-key ucla_lung_v1 --encoder uni --target-mpp 0.5 \
        --wsi-dir <wsi_dir> --trident-dir <trident_patches_dir>

    python scripts/ops/gpu_job.py --name eagle_ucla --out-dir $EAF_WSI_ROOT/results/gpu_jobs/eagle_ucla -- \
      python scripts/features/cache_lowres_tiles.py --cache-key ucla_lung_v1 --encoder ctranspath --target-mpp 2 \
        --wsi-dir $EAF_WSI_ROOT/datasets/downstream/wsi_level/ucla_lung_v1/wsi \
        --trident-dir $EAF_WSI_ROOT/datasets/downstream/wsi_level/ucla_lung_v1/artifacts/trident/20x_512px_0px_overlap/patches \
        --scores eagle --max-slides 2
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline import baseline_encoders as be  # noqa: E402
from src.wsi_pipeline import baseline_external as bx  # noqa: E402
from src.wsi_pipeline.cache_contracts import TileCacheSpec  # noqa: E402
from src.wsi_pipeline.numpy_store import NumpyStoreWriter, read_array, read_metadata  # noqa: E402
from src.wsi_pipeline.patch_dataset import OpenSlideCoordinateDataset  # noqa: E402
from src.wsi_pipeline.tile_cache_pipeline import TileCacheItem, TileCacheRunConfig, cache_many_slides  # noqa: E402

# .czi: SURGEN (CZI reader); .dcm: CPTAC (IDC DICOM, opened by OpenSlide; slide id = the instance uuid = file stem)
WSI_EXTS = (".svs", ".ndpi", ".tif", ".tiff", ".mrxs", ".scn", ".vms", ".bif", ".czi", ".dcm")


def write_coords(path: Path, coords: np.ndarray, size_l0: int, extra: dict, pyramid: bool = True) -> None:
    with NumpyStoreWriter(path, {"patch_size_level0": int(size_l0), "read_from_pyramid": pyramid, **extra},
                          replace=True) as store:
        store.write("coords", np.asarray(coords, np.int64))


def trident_mpp0(patches_h5: Path) -> float:
    """Level-0 MPP implied by TRIDENT's 20x/512-px footprint (``256 / patch_size_level0``): the geometry the TRIDENT,
    Full TITAN and WSI-EAF caches used. Same fallback as ``baseline_encoders.run_prepass`` (the timed EAGLE path)."""
    import h5py

    with h5py.File(patches_h5, "r") as f:
        return 256.0 / float(f["coords"].attrs["patch_size_level0"])


def eagle_grid(wsi: Path, fallback_mpp0: float | None = None, read_threads: int = 8) -> tuple[np.ndarray, int, dict]:
    """``fallback_mpp0`` is used only when openslide's mpp-x is missing/implausible (e.g. Valentino TIFFs whose
    XResolution 0.22 is tagged as px/inch -> mpp-x 115454)."""
    slide = be.open_wsi(wsi)  # OpenSlide, or the CZI reader (SURGEN)
    try:
        mpp0 = be.slide_mpp(slide, fallback_mpp0)
        grid, size = be.stamp_grid(*be.wsi_dimensions(slide), mpp0)
        read: dict = {}
        tiles = be.read_tiles(slide, grid, size, be.EAGLE_TILE_PX, threads=read_threads, info=read)
    finally:
        slide.close()
    keep = np.array([not be.canny_rejected(np.asarray(t)) for t in tiles], bool)
    return grid[keep], size, {"mpp0": mpp0, "n_grid": int(len(grid)), "n_canny_kept": int(keep.sum()),
                              "level0_fallback": read["level0_fallback"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-key", required=True, help="cohort cache key, e.g. ucla_lung_v1 (configs/registry/datasets.toml)")
    ap.add_argument("--encoder", choices=("ctranspath", "gigapath_flash", "uni"), default="ctranspath")
    ap.add_argument("--target-mpp", type=float, choices=(0.5, 2.0), default=2.0)
    ap.add_argument("--wsi-dir", type=Path, required=True, help="searched recursively for <slide_id>.<ext>")
    ap.add_argument("--trident-dir", type=Path, required=True, help="TRIDENT 20x *_patches.h5 dir (defines slides + tissue)")
    ap.add_argument("--scores", choices=("none", "eagle"), default="none")
    ap.add_argument("--slide-ids", nargs="*", help="restrict to these slide ids")
    ap.add_argument("--max-slides", type=int)
    ap.add_argument("--data-root", type=Path, default=Path(os.environ.get("EAF_WSI_ROOT", "/data2/home/vcivale/projects/imaging/data/WSI")))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--read-threads", type=int, default=8,
                    help="threads of the CPU-bound EAGLE grid read + decode (whole slide at 2 MPP, before the GPU stage)")
    args = ap.parse_args(argv)
    gpf = args.encoder != "ctranspath"  # native 0.5 MPP grid: 2x2 split of the TRIDENT 20x tiles
    if (args.target_mpp == 0.5) != gpf or (gpf and args.scores != "none"):
        ap.error("gigapath_flash/uni <-> --target-mpp 0.5 (no --scores); ctranspath <-> --target-mpp 2")

    import torch

    if args.device.startswith("cuda"):
        from src.wsi_pipeline.gpu_lock import guard_current_process_for_cuda

        guard_current_process_for_cuda()
    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")

    mpp_tag = f"{args.target_mpp:g}mpp"
    out_dir = args.data_root / "caches/tile_eaf" / args.cache_key / f"{args.encoder}@{mpp_tag}"
    coords_dir = out_dir / "_coords"
    wsi_by_id = {p.stem: p for p in args.wsi_dir.rglob("*") if p.suffix.lower() in WSI_EXTS}
    patch_files = sorted(args.trident_dir.glob("*_patches.h5"))
    slide_ids = [p.name[: -len("_patches.h5")] for p in patch_files]
    if args.slide_ids:
        slide_ids = [s for s in slide_ids if s in set(args.slide_ids)]
    slide_ids = [s for s in slide_ids if s in wsi_by_id][: args.max_slides]
    if not slide_ids:
        raise SystemExit("no slide matched between --trident-dir and --wsi-dir")

    # 1) low-res coords registries (cheap; the EAGLE grid also runs the Canny pass here)
    items, grid_info = [], {}
    for sid in slide_ids:
        cpath = coords_dir / f"{sid}.npyd"
        if gpf and (args.overwrite or not (cpath / "metadata.json").is_file()):
            tri = OpenSlideCoordinateDataset(wsi_by_id[sid], args.trident_dir / f"{sid}_patches.h5", None, output_size=1)
            coords, size = bx.split_2x2(tri.coords, tri.patch_size_level0)
            write_coords(cpath, coords, size, {"slide_id": sid, "target_mpp": 0.5, "grid": "trident_512px_20x_split_2x2",
                                               "trident_patch_size_level0": tri.patch_size_level0}, pyramid=False)
        elif args.overwrite or not (cpath / "metadata.json").is_file():
            coords, size, info = eagle_grid(wsi_by_id[sid], trident_mpp0(args.trident_dir / f"{sid}_patches.h5"),
                                            read_threads=args.read_threads)
            # corrupt pyramid level -> the tile cache must also read level 0
            write_coords(cpath, coords, size, {"slide_id": sid, "target_mpp": args.target_mpp, **info},
                         pyramid=not info["level0_fallback"])
        grid_info[sid] = read_metadata(cpath)
        items.append(TileCacheItem(sid, sid, wsi_by_id[sid], cpath))

    # 2) tile cache through the standard pipeline
    if gpf:  # real last-block CLS attention (HookedViTTileTeacherAdapter), CLS embeddings (384-d GPF, 1024-d UNI)
        adapter = bx.load_tile_encoder(args.encoder, device=device)
        spec = TileCacheSpec(tile_encoder=adapter.name, model_revision=adapter.revision, input_mag=20,
                             patch_size=adapter.input_size, stride=adapter.input_size, input_mpp=0.5,
                             dataset=args.cache_key)
    else:
        adapter = be.CTransPathAdapter.from_default_weights(device=device)
        spec = TileCacheSpec(tile_encoder=adapter.name, model_revision=adapter.revision,
                             input_mag=int(round(10 / args.target_mpp)), patch_size=be.EAGLE_TILE_PX,
                             stride=be.EAGLE_TILE_PX, input_mpp=args.target_mpp, dataset=args.cache_key,
                             attention_reduction="none_placeholder")
    config = TileCacheRunConfig(output_dir=out_dir, batch_size=args.batch_size, num_workers=args.num_workers,
                                device=str(device), overwrite=args.overwrite, profile=True)
    started = time.time()
    rows = cache_many_slides(items, adapter=adapter, spec=spec, config=config)
    errors = [r for r in rows if r.get("status") == "error"]

    # 3) selector scores
    score_rows = []
    if args.scores != "none":
        del adapter
        scorer = be.load_chief(device=device)
        score_dir = out_dir.parent / f"{args.scores}_scores@{mpp_tag}"
        for row in rows:
            if row.get("status") == "error":
                continue
            sid = row["slide_id"]
            cache = out_dir / f"{sid}.npyd"
            coords = read_array(cache, "coords").astype(np.int64)
            feats = torch.from_numpy(read_array(cache, "tile_embeddings")).float().to(device)
            size = int(grid_info[sid]["patch_size_level0"])
            scores = be.chief_scores(scorer, feats)
            scorer_id = "chief_attention_raw"
            be.write_selection_scores(score_dir / f"{sid}.npyd", slide_id=sid, coords=coords,
                                      scores=scores.float().cpu().numpy(), patch_size_level0=size, scorer=scorer_id,
                                      metadata={"method": args.scores, "source_cache": str(cache),
                                                "target_mpp": args.target_mpp})
            score_rows.append({"slide_id": sid, "n_lowres": int(len(coords))})

    git_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    weights = ({args.encoder: bx.REFERENCES[args.encoder]} if gpf else
               {"ctranspath": {"path": str(be.weights_path("ctranspath")), "sha256": be.CTRANSPATH_SHA256}})
    if args.scores == "eagle":
        path = be.weights_path("chief")
        weights["chief"] = {"path": str(path), "sha256": be.sha256_file(path)}
    provenance = {
        "method": {"gigapath_flash": "gigapath_flash", "uni": "tc_ssa"}.get(args.encoder, "eagle"),
        "reference_repos": be.REFERENCE_REPOS, "spec": spec.metadata(), "target_mpp": args.target_mpp,
        "grid": "trident_512px_20x_split_2x2" if gpf else "stamp_2mpp_224px_canny40_100_min2pct",
        "tile_read": ("level 0, bicubic resize to 256 px, then the official transform" if gpf else
                      "openslide pyramid level with downsample <= footprint/out_px, bicubic resize"),
        "weights": weights, "git_sha": git_sha, "timestamp_utc": time.strftime("%FT%TZ", time.gmtime()),
        "elapsed_s": time.time() - started, "slides": rows, "grid_info": grid_info, "scores": score_rows,
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2, default=str) + "\n")
    print(json.dumps({"out_dir": str(out_dir), "built": sum(r.get("status") == "built" for r in rows),
                      "skipped": sum(r.get("status") == "skipped_valid" for r in rows), "errors": len(errors),
                      "scored": len(score_rows)}, indent=2))
    for row in errors[:10]:
        print(f"  ERROR {row['slide_id']}: {row.get('error')}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
