#!/usr/bin/env python
"""Slide embeddings for the training-free tile-selection baselines of `wsi_baselines_v1` (docs/wsi_baselines.md).

For every slide of a benchmark cache: read the tile cache, select tiles (src/wsi_pipeline/tile_selection.py),
run a readout on the selected tiles only, write one `eaf.wsi.fm_output.v1` record per slide.

  eaf setting  tile cache read (caches/tile_eaf/<cache_key>/...)   readout `titan`
  none         conch_v15                         (Full CONCH v1.5)  full TITAN            (FF arm)
  tile         conch_v15__pruned_src02_keep15    (Tile-EAF)         full TITAN            (EF arm)
  tile_wsi     conch_v15__pruned_src02_keep15    (Tile-EAF)         frozen WSI-EAF TITAN  (EE arm, eaf_final)
  readout `meanpool` = mean of the selected tile embeddings (none | tile only).
  EAF ablations (cls_topk, rand_tok; --eaf none|tile --readout titan, --budgets 0.15): all tiles go to frozen
  vanilla TITAN, which prunes its own tokens after WSI-EAF's prune block (token_baselines.py).

Selection runs on level-0 coords, identical in both caches (checked per slide, hard failure on mismatch), so the
same (method, budget, seed) selects the same tiles in every eaf setting -- except ttis, which clusters the features
of the cache being read (= what a deployed pipeline sees). cluster_k (Yottixel) clusters each tile's mean RGB at 5x,
read from the raw WSI (--wsi-dir; baseline_encoders.yottixel_rgb_features), so it is paired across eaf settings too.
Selecting from an existing full cache equals selecting before encoding (CONCH is per-tile); the time saving is
measured separately (scripts/evaluation/run_wsi_efficiency_benchmark.py).

EAGLE score side cache (written by scripts/features/cache_lowres_tiles.py):
  caches/tile_eaf/<cache_key>/eagle_scores@2mpp/[<cohort>/]<slide>.npyd, with
    coords            [M, 2] level-0 xy of the low-res tile top-left corners
    selection_scores  [M]    per low-res tile score, higher = keep (CHIEF attention)
    metadata.json     must carry `patch_size_level0` = low-res tile footprint in level-0 px (top level or in
                      spec_json), or pass --lowres-size-l0.
  eagle: top-k low-res tiles by selection_scores, then every 0.5 MPP tile whose centre lies in a
  selected footprint (`--zoom center`, the "2x2" EAGLE zoom) or overlaps it (`--zoom any`).
  eagle has exactly three settings: +EAF = zoom-in, --eaf tile_wsi --readout titan; the two re-encoder ones below; and
  eagle --reencoder virchow2 (original EAGLE, knob k<k>_virchow2, eaf none, meanpool only): no zoom-in; the k
  selected 2 MPP / 224 px tiles themselves are read from the WSI (--wsi-dir) and encoded by Virchow2 (class
  token), then averaged (KatherLab/EAGLE@8d6af5a eagle/main_feature_extraction.py L341-386).
  eagle --reencoder virchow2_eaf (EAGLE + Virchow2 Tile-EAF, knob k<k>_virchow2eaf, eaf tile, meanpool only): the SAME
  selection and tiles as the original, but the class token comes from the Virchow2 Tile-EAF student (forecaster-guided
  token pruning at block 2, keep 15%, LoRA; efficiency.resolve_virchow2_eaf) instead of the full Virchow2.

GigaPath-Flash (--method gigapath_flash --eaf none --readout longnet, no budgets; rep bl__gigapath_flash__all__none__longnet):
its own original pipeline, no selection: every tile of caches/tile_eaf/<key>/gigapath_flash@0.5mpp (ViT-S/16 384-d CLS
on the 2x2 split of the TRIDENT tiles, scripts/features/cache_lowres_tiles.py --encoder gigapath_flash) -> official
LongNet slide encoder gigapath_slide_enc12l384d (coords in 20x px, last-layer CLS; fp16 autocast on CUDA).

Output: caches/wsi_eaf/<out-cache-key>/bl__<method>__<knob>__<eaf>__<readout>/[<cohort>/]<slide>.npyd
(+ provenance.json, selection.csv). Resume-safe (complete slides are skipped). Evaluators consume a dir through
their cache-override flags (docs/wsi_baselines.md).

  python scripts/features/export_baseline_embeddings.py --cache-key ucla_lung_v1 --method random_k \\
      --budgets 0.1 --seeds 0 1 --eaf none --readout meanpool --dry-run
  python scripts/ops/gpu_job.py --name bl_ucla --out-dir $EAF_WSI_ROOT/results/gpu_jobs/bl_ucla -- \\
      python scripts/features/export_baseline_embeddings.py --cache-key ucla_lung_v1 --method grid --budgets 2 3 4 \\
      --eaf tile_wsi --readout titan --device cuda:0
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.features.export_wsi_eaf_embeddings import (  # noqa: E402
    git_state, resolve_representation, sha256_file, skip_reason_for_exception)
from src.data.wsi.layout import StoreLayout  # noqa: E402
from src.models.wsi import token_baselines as tb  # noqa: E402
from src.wsi_pipeline import baseline_encoders as be  # noqa: E402
from src.wsi_pipeline import tile_selection as ts  # noqa: E402
from src.wsi_pipeline.efficiency import (  # noqa: E402
    EAGLE_SETTINGS, resolve_representation_arm, resolve_virchow2_eaf, verify_checkpoint)
from src.wsi_pipeline.io import WSIOutputRecord, output_is_complete, write_wsi_output_record  # noqa: E402
from src.wsi_pipeline.numpy_store import preferred_path, read_array, read_metadata  # noqa: E402

SCHEMA = "eaf.wsi.fm_output.v1"
TOKEN_METHODS = tb.METHODS  # EAF ablations inside frozen TITAN (token_baselines.py)
GPF = "gigapath_flash"  # own original pipeline (baseline_external), every tile, LongNet readout
METHODS = ("random_k", "grid", "cluster_k", "ttis", "eagle", GPF) + TOKEN_METHODS
EAF_ARM = {"none": "full_tile__full_wsi", "tile": "tile_eaf__full_wsi", "tile_wsi": "eaf_final"}
DEFAULT_SIDE = {"eagle": "eagle_scores@2mpp"}  # cache_lowres_tiles.py --scores
FEATURES = {"cluster_k": "mean RGB at 5x per tile from the raw WSI (Yottixel helper_functions.py L137-145)",
            "ttis": "self: tile embeddings of the cache being read (TTIS official)"}
REFERENCES = {
    **ts.REFERENCES,
    "random_k": {"repo": None, "note": "uniform random subset (EAGLE's own null, Neidlinger et al. 2026)"},
    "grid": {"repo": None, "note": "uniform lattice subsampling, every s-th row/column"},
    "eagle": {"repo": "https://github.com/KatherLab/EAGLE", "license": "GPL-3.0 (CHIEF weights: request-only, non-commercial)"},
    **tb.REFERENCES,
    GPF: None,  # filled from baseline_external.REFERENCES in main (lazy import)
}
# .czi: SURGEN (CZI reader); .dcm: CPTAC (IDC DICOM, opened by OpenSlide; slide id = the instance uuid = file stem)
WSI_EXTS = (".svs", ".ndpi", ".tif", ".tiff", ".mrxs", ".scn", ".vms", ".bif", ".czi", ".dcm")
#: eagle re-encoders that read the k selected 2 MPP tiles themselves (no zoom-in): --reencoder -> knob suffix / settings key
LOWRES_REENCODERS = {"virchow2": "virchow2", "virchow2_eaf": "virchow2eaf"}
SELECTION_FIELDS = ("cohort", "slide_id", "n_tiles", "n_selected", "n_lowres", "n_lowres_selected", "lattice_step",
                    "status", "select_s", "readout_s")


def parse_budget(method: str, text: str) -> int | float:
    if method == "grid":
        s = int(text)
        if s < 1:
            raise ValueError("grid budgets are strides >= 1")
        return s
    return float(text) if "." in text else int(text)


def knob(method: str, budget, seed: int, zoom: str, reencoder: str = "conch_v15") -> str:
    if method == GPF:
        return "all"
    if method in TOKEN_METHODS:
        return f"r{float(budget):.2f}" + (f"_s{seed}" if method == "rand_tok" else "")
    if method == "grid":
        return f"g{budget}"
    if method == "eagle":
        if reencoder in LOWRES_REENCODERS:
            return f"k{budget}_{LOWRES_REENCODERS[reencoder]}"
        return f"k{budget}" + ("" if zoom == "center" else f"_z{zoom}")
    b = f"r{budget:.2f}" if isinstance(budget, float) else f"k{budget}"
    return f"{b}_s{seed}"


def representation_id(method, budget, seed, eaf, readout, zoom="center", reencoder="conch_v15") -> str:
    return f"bl__{method}__{knob(method, budget, seed, zoom, reencoder)}__{eaf}__{readout}"


def cohorts_of(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    subs = sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.endswith(".npyd")
                  and not d.name.startswith((".", "_")) and any(d.glob("*.npyd")))
    return subs or [""]


def slide_ids(root: Path, cohort: str) -> list[str]:
    d = root / cohort
    return sorted(p.stem for p in d.glob("*.npyd")) if d.is_dir() else []


def slide_path(root: Path, cohort: str, sid: str) -> Path | None:
    for p in (root / cohort / f"{sid}.npyd", root / f"{sid}.npyd"):
        if p.exists():
            return preferred_path(p)
    return None


def lowres_size_l0(path: Path, override: int | None) -> int:
    if override:
        return int(override)
    meta = read_metadata(path)
    if "patch_size_level0" not in meta and "spec_json" in meta:
        meta = {**meta, **json.loads(meta["spec_json"])}
    registry = path.parent / "_coords" / path.name  # cache_lowres_tiles.py keeps the footprint in its coords registry
    if "patch_size_level0" not in meta and registry.exists():
        meta = read_metadata(registry)
    if "patch_size_level0" not in meta:
        raise ValueError(f"{path}: metadata has no patch_size_level0 (low-res footprint); pass --lowres-size-l0")
    return int(meta["patch_size_level0"])


def wsi_index(wsi_dir: Path) -> dict:
    return {p.stem: p for p in wsi_dir.rglob("*") if p.suffix.lower() in WSI_EXTS}


def select_for_slide(args, method, budget, seed, coords, feats, step, side_path, memo, wsi_path=None):
    """-> (selected high-res indices, n_lowres, n_lowres_selected). ``memo``: per-slide cache (TTIS clusters and
    Yottixel RGB features do not depend on the budget, so they are computed once per slide)."""
    if method in TOKEN_METHODS or method == GPF:  # every tile goes to the slide encoder (TITAN prunes inside)
        return np.arange(len(coords)), None, None
    if method == "eagle":
        low_xy, low_scores = read_array(side_path, "coords"), read_array(side_path, args.score_key)
        low_sel = ts.topk_scores(low_scores, budget)
        if args.reencoder in LOWRES_REENCODERS:  # original EAGLE (and its Tile-EAF): the low-res tiles themselves, no zoom-in
            return low_sel, len(low_xy), len(low_sel)
        idx = ts.map_lowres_to_highres(low_xy[low_sel], lowres_size_l0(side_path, args.lowres_size_l0), coords, step,
                                       mode=args.zoom)
        return idx, len(low_xy), len(low_sel)
    features = None
    if method == "ttis":
        if seed not in memo:
            memo[seed] = ts.ttis_clusters(coords, feats, n_clusters=args.ttis_n_clusters, seed=seed)
        return np.unique(ts.ttis_sample(feats, memo[seed], ts.budget_ratio(budget, len(coords)))), None, None
    if method == "cluster_k":
        if "rgb" not in memo:  # footprint = the TRIDENT tile = the lattice step
            import openslide

            slide = openslide.OpenSlide(str(wsi_path))
            try:
                memo["rgb"] = be.yottixel_rgb_features(slide, coords, step)
            finally:
                slide.close()
        features = memo["rgb"]
    return ts.select_tiles(method, coords, features=features, budget=budget, seed=seed, patch_size_level0=step,
                           stride=budget if method == "grid" else None), None, None


def build_readout(args, root: Path, arm):
    """-> (callable(tiles[N,D] f32, coords[N,2]) -> 1D embedding, provenance dict)."""
    if args.readout == "meanpool":
        return (lambda tiles, coords, psl0=None: tiles.astype(np.float32).mean(0)), {"readout": "meanpool"}
    import torch

    if str(args.device).startswith("cuda"):
        from src.wsi_pipeline.gpu_lock import guard_current_process_for_cuda

        print("gpu guard:", guard_current_process_for_cuda(), flush=True)
    device = torch.device(args.device)
    # TITAN patch_size_lv0 = the per-slide lattice step of the FULL slide (passed in by the caller as `psl0`;
    # computed before selection, which may thin the lattice), unless --patch-size-level0 forces a value.
    last = {}
    if args.eaf == "tile_wsi":
        from src.evaluation.checkpoints import _load_pruned_titan

        ckpt = Path(arm.wsi_eaf_checkpoint)
        sha = verify_checkpoint(ckpt, arm.wsi_eaf_checkpoint_sha256)
        model, meta = _load_pruned_titan(ckpt, device=device, hf_token=args.hf_token)
        fc = Path(torch.load(ckpt, map_location="cpu", weights_only=False)["args"]["forecaster_checkpoint"])

        def run(tiles, coords, psl0):
            model.patch_size_level0 = psl0  # slide step of the full slide, not of the (possibly thinned) selection
            with torch.no_grad():
                return model(torch.from_numpy(tiles).float().to(device), torch.from_numpy(coords).long().to(device))
        prov = {"readout": "titan_pruned_wsi_eaf", "wsi_eaf_checkpoint": str(ckpt), "wsi_eaf_checkpoint_sha256": sha,
                "wsi_forecaster_checkpoint": str(fc), "wsi_forecaster_sha256": sha256_file(fc), "student_meta": meta}
    else:
        from src.wsi_pipeline.wsi_models.titan import TitanAdapter

        model = TitanAdapter(token=args.hf_token).model.to(device).eval()

        def run(tiles, coords, psl0):  # same call + fp16 autocast as cache_wsi_teacher.py / TitanAdapter.encode
            with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                                        enabled=device.type == "cuda"):
                return model.encode_slide_from_patch_features(torch.from_numpy(tiles).float().to(device),
                                                              torch.from_numpy(coords).long().to(device), psl0)
        prov = {"readout": "titan_full", "titan_model": TitanAdapter.name}
        if args.method in TOKEN_METHODS:  # frozen vanilla TITAN + one token pruning after WSI-EAF's prune block
            geo = tb.wsi_eaf_prune_geometry(root)
            wrappers: dict = {}

            def run(tiles, coords, psl0, budget, seed):
                m = wrappers.setdefault((budget, seed), tb.TokenBaselineTitan(
                    model, args.method, layer=geo["layer"], keep_ratio=float(budget), seed=seed))
                m.patch_size_level0 = psl0
                with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                                            enabled=device.type == "cuda"):
                    out = m(torch.from_numpy(tiles).float().to(device), torch.from_numpy(coords).long().to(device))
                last.clear()
                last.update(wsi_tokens_kept=m.last_tokens_kept)
                return out
            prov = {"readout": f"titan_full+{args.method}", "titan_model": TitanAdapter.name, "token_baseline": {
                "layer": geo["layer"], "geometry_source": geo, "training_free": True, "lora": False,
                "rounding": "max(1, round(keep_ratio * n_patches)) patch tokens + CLS (WSI-EAF's)"}}
    if args.eaf in ("tile", "tile_wsi"):
        prov["tile_eaf_checkpoint"] = arm.tile_eaf_checkpoint
        prov["tile_eaf_checkpoint_sha256"] = arm.tile_eaf_checkpoint_sha256
    prov["titan_patch_size_level0"] = args.patch_size_level0 or "per_slide_lattice_step"
    fn = lambda t, c, psl0, *k: run(t, c, psl0, *k).detach().float().cpu().numpy().reshape(-1)  # noqa: E731
    fn.last = last  # token baselines: per-slide kept-token count, written into the record metadata
    return fn, prov


def build_virchow2_readout(args, root: Path):
    """Original EAGLE re-encoding (main_feature_extraction.py L349-386): the selected 2 MPP / 224 px tiles ->
    Virchow2 official transform -> class token output[:, 0] (fp16 autocast on CUDA, fp32 on CPU) -> mean.
    ``--reencoder virchow2_eaf``: same tiles and mean, class token of the Virchow2 Tile-EAF student (its own THUNDER
    Virchow2 transform, checked equal to the official one in the provenance).
    -> (callable(low_coords[k,2], slide_id, side_path) -> [1280], provenance dict)."""
    import torch

    from src.wsi_pipeline import baseline_external as bx

    if str(args.device).startswith("cuda"):
        from src.wsi_pipeline.gpu_lock import guard_current_process_for_cuda

        print("gpu guard:", guard_current_process_for_cuda(), flush=True)
    device = torch.device(args.device)
    eaf_student = args.reencoder == "virchow2_eaf"
    ad = bx.load_tile_encoder("virchow2", device="cpu" if eaf_student else device, hf_token=args.hf_token)
    student_prov: dict = {}
    if eaf_student:
        from src.wsi_pipeline.model_adapters import PrunedLoRATileTeacherAdapter

        ck = resolve_virchow2_eaf(root)
        shas = {k: verify_checkpoint(Path(ck[k]), ck[f"{k}_sha256"]) for k in ("tile_eaf_checkpoint", "forecaster_checkpoint")}
        student = PrunedLoRATileTeacherAdapter(pruned_adapter_ckpt=ck["tile_eaf_checkpoint"],
                                               forecaster_ckpt=ck["forecaster_checkpoint"], device=device)
        if repr(student.transform) != repr(ad.transform):  # the student must see exactly EAGLE's preprocessing
            raise RuntimeError(f"Virchow2 Tile-EAF transform differs from EAGLE's:\n{student.transform}\n{ad.transform}")
        ad_tf, ad_revision = ad.transform, ad.revision
        del ad  # the full Virchow2 was only loaded (on CPU) to compare the transform with EAGLE's
        student.pruned_encoder.eval()
        embed = student.pruned_encoder  # forward(images[B,3,224,224]) -> class token [B,1280] after pruning at block 2
        student_prov = {"tile_eaf_checkpoint": ck["tile_eaf_checkpoint"], "tile_eaf_checkpoint_sha256": shas["tile_eaf_checkpoint"],
                        "forecaster_checkpoint": ck["forecaster_checkpoint"],
                        "forecaster_checkpoint_sha256": shas["forecaster_checkpoint"],
                        "prune_layer": student.prune_layer, "keep_ratio": student.keep_ratio,
                        "n_patches": student.n_patches, "student_revision": student.revision}
    else:
        embed, ad_tf, ad_revision = bx.tile_embed_fn(ad), ad.transform, ad.revision
    wsi = wsi_index(args.wsi_dir)

    def run(low_coords, sid, side_path):
        if sid not in wsi:
            raise FileNotFoundError(f"no WSI for {sid} under {args.wsi_dir}")
        slide = be.open_wsi(wsi[sid])  # OpenSlide, or the CZI reader (SURGEN)
        try:
            imgs = be.read_tiles(slide, low_coords, lowres_size_l0(side_path, args.lowres_size_l0), be.EAGLE_TILE_PX)
        finally:
            slide.close()
        cls = []
        for i in range(0, len(imgs), 64):
            x = torch.stack([ad_tf(im) for im in imgs[i:i + 64]]).to(device)
            with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                                        enabled=device.type == "cuda"):
                cls.append(embed(x))
        return torch.cat(cls).mean(0).float().cpu().numpy()

    return run, {"readout": "meanpool", "tile_encoder": "virchow2_tile_eaf" if student_prov else "virchow2",
                 "tile_encoder_reference": bx.REFERENCES["virchow2"], **({"student": student_prov} if student_prov else {}),
                 "tile_encoder_revision": ad_revision, "transform": repr(ad_tf), "token": "class token output[:, 0]",
                 "tile_read": "openslide pyramid level <= footprint/224, bicubic resize to 224 (baseline_encoders.read_tiles)",
                 "precision": "fp16 autocast on CUDA, fp32 on CPU (as EAGLE)", "wsi_dir": str(args.wsi_dir)}


def build_gigapath_flash_readout(args, read_root: Path):
    """Official GigaPath-Flash slide encoder on all native tiles -> (callable(tiles, coords, cohort, sid) -> [384], prov)."""
    import torch

    from src.wsi_pipeline import baseline_external as bx

    if str(args.device).startswith("cuda"):
        from src.wsi_pipeline.gpu_lock import guard_current_process_for_cuda

        print("gpu guard:", guard_current_process_for_cuda(), flush=True)
    device = torch.device(args.device)
    fn = bx.slide_embed_fn(bx.load_slide_encoder(device=device))

    def run(tiles, coords, cohort, sid):  # sub-tile level-0 size from the cache's coords registry (per slide)
        sub = int(read_metadata(read_root / cohort / "_coords" / f"{sid}.npyd")["patch_size_level0"])
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                                    enabled=device.type == "cuda"):  # pipeline.py L186
            out = fn(torch.from_numpy(tiles).float().to(device), torch.from_numpy(coords).long().to(device), sub)
        return out.float().cpu().numpy().reshape(-1)

    return run, {"readout": "longnet", "slide_encoder": "gigapath_slide_enc12l384d (global_pool=False, last-layer CLS)",
                 "attention_kernel": bx.attention_kernel(), "coords": "level-0 * 256 / sub-tile level-0 size = 20x px",
                 "precision": "fp16 autocast on CUDA, fp32 on CPU"}


def eagle_selector_provenance(side_root: Path) -> dict:
    """EAGLE commit + CTransPath/CHIEF sha256 recorded by cache_lowres_tiles.py next to the score cache."""
    p = side_root.parent / f"ctranspath@{side_root.name.split('@')[-1]}" / "provenance.json"
    weights = json.loads(p.read_text()).get("weights") if p.is_file() else None
    return {"reference_repos": be.REFERENCE_REPOS, "selector_weights": weights, "selector_cache_provenance": str(p)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-key", required=True, help="benchmark cache key, e.g. tcga_v1, cptac_v1, ucla_lung_v1")
    ap.add_argument("--cohorts", nargs="+", default=None, help="default: cohort sub-dirs of the tile cache, or flat")
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--budgets", nargs="+", default=None,
                    help="ratio (has '.') or absolute k; grid: stride; eagle: k low-res tiles; gigapath_flash: none")
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="default: the official random_state (cluster_k 724, ttis 2025), else 0")
    ap.add_argument("--eaf", required=True, choices=tuple(EAF_ARM))
    ap.add_argument("--readout", required=True, choices=("titan", "meanpool", "longnet"))
    ap.add_argument("--side-cache", default=None, help="eagle score cache (default eagle_scores@2mpp)")
    ap.add_argument("--score-key", default="selection_scores")
    ap.add_argument("--lowres-size-l0", type=int, default=None, help="low-res footprint (level-0 px) if not in metadata")
    ap.add_argument("--zoom", choices=("center", "any"), default="center")
    ap.add_argument("--reencoder", choices=("conch_v15", *LOWRES_REENCODERS), default="conch_v15",
                    help="eagle: conch_v15 = zoom-in to the eaf tile cache; virchow2 = original EAGLE (knob k<k>_virchow2); "
                         "virchow2_eaf = EAGLE + Virchow2 Tile-EAF (knob k<k>_virchow2eaf)")
    ap.add_argument("--wsi-dir", type=Path, default=None,
                    help="cluster_k and --reencoder virchow2: searched recursively for <slide_id>.<ext>")
    ap.add_argument("--ttis-n-clusters", type=int, default=256)
    ap.add_argument("--patch-size-level0", type=int, default=None,
                    help="force TITAN patch_size_level0 (default: per-slide lattice step = the Full/EAF caches' value)")
    ap.add_argument("--out-cache-key", default=None, help="default = --cache-key (use smoke_* for tests)")
    ap.add_argument("--out-root", type=Path, default=None, help="override caches/wsi_eaf/<out-cache-key> (smoke tests)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--hf-token", default=None)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N slides per cohort")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    gpf = args.method == GPF
    if gpf != (args.readout == "longnet") or (gpf and (args.eaf != "none" or args.budgets)):
        ap.error("gigapath_flash is original only: --eaf none --readout longnet, no --budgets (no Tile-/WSI-EAF exists "
                 "for its encoders); longnet is gigapath_flash's readout only")
    if args.budgets is None and not gpf:
        ap.error("--budgets is required")
    if args.eaf == "tile_wsi" and args.readout == "meanpool":
        ap.error("tile_wsi changes only the slide encoder; meanpool with Tile-EAF tiles is --eaf tile")
    if args.method in TOKEN_METHODS and (args.eaf not in ("none", "tile") or args.readout != "titan"):
        ap.error("token baselines run inside frozen vanilla TITAN (no LoRA): --eaf none|tile --readout titan")
    v2 = args.reencoder in LOWRES_REENCODERS
    if v2 and args.method != "eagle":
        ap.error("--reencoder virchow2 / virchow2_eaf is for --method eagle")
    variant = LOWRES_REENCODERS.get(args.reencoder, "conch")
    if args.method == "eagle" and (args.eaf, args.readout) != EAGLE_SETTINGS[variant]:  # user decisions 2026-10-09, 2026-10-19
        ap.error("eagle has three settings: --reencoder virchow2 --eaf none --readout meanpool (original), "
                 "--reencoder virchow2_eaf --eaf tile --readout meanpool (Virchow2 Tile-EAF) or "
                 "--eaf tile_wsi --readout titan (+EAF through CONCH); EAGLE + full CONCH was dropped (docs/wsi_baselines.md)")
    if (v2 or args.method == "cluster_k") and args.wsi_dir is None:
        ap.error("cluster_k and --reencoder virchow2 / virchow2_eaf read the raw WSI: pass --wsi-dir")
    budgets = [None] if gpf else [parse_budget(args.method, b) for b in args.budgets]
    if args.method in TOKEN_METHODS and not all(isinstance(b, float) for b in budgets):
        ap.error("token baselines take keep ratios, e.g. --budgets 0.15")
    seeds = (args.seeds or [{"cluster_k": 724, "ttis": 2025}.get(args.method, 0)]) \
        if args.method in ("random_k", "cluster_k", "ttis", "rand_tok") else [0]
    side = args.side_cache or DEFAULT_SIDE.get(args.method)

    layout = StoreLayout.from_root()
    root = Path(layout.root)
    arm = resolve_representation_arm(EAF_ARM[args.eaf], eaf_wsi_root=root)
    tiles_base = root / "caches/tile_eaf" / args.cache_key
    full_root = tiles_base / "conch_v15"
    pruned_root = tiles_base / f"conch_v15__pruned_{resolve_representation('eaf_final')['tile_eaf_variant_id']}"
    side_root = tiles_base / side if side else None
    read_root = (tiles_base / "gigapath_flash@0.5mpp" if gpf else side_root if v2 else
                 full_root if args.eaf == "none" else pruned_root)
    list_root = read_root if gpf else pruned_root if pruned_root.is_dir() else full_root
    cohorts = args.cohorts or cohorts_of(list_root)
    reps = [(b, s, representation_id(args.method, b, s, args.eaf, args.readout, args.zoom, args.reencoder))
            for b in budgets for s in seeds]
    out_base = args.out_root or root / "caches/wsi_eaf" / (args.out_cache_key or args.cache_key)

    plan = {}
    for c in cohorts:
        sids = slide_ids(list_root, c)
        plan[c] = {"n_slides": len(sids), "n_readable": sum(slide_path(read_root, c, s) is not None for s in sids)}
    print(json.dumps({"read_root": str(read_root), "side_root": str(side_root) if side_root else None,
                      "cohorts": plan, "representations": [r for _, _, r in reps], "out_base": str(out_base),
                      "titan_patch_size_level0": args.patch_size_level0 or "per_slide_lattice_step"}, indent=2))
    if not read_root.is_dir():
        print(f"error: tile cache missing: {read_root}", file=sys.stderr)
        return 2
    if side_root is not None and not side_root.is_dir():
        print(f"error: side cache missing: {side_root} (produced by scripts/features/cache_lowres_tiles.py)", file=sys.stderr)
        return 2
    if args.dry_run:
        return 0

    if gpf:
        from src.wsi_pipeline.baseline_external import REFERENCES as BX_REFERENCES

        REFERENCES[GPF] = BX_REFERENCES[GPF]
    readout, readout_prov = (build_gigapath_flash_readout(args, read_root) if gpf else
                             build_virchow2_readout(args, root) if v2 else build_readout(args, root, arm))
    if args.method == "eagle":
        readout_prov["eagle_selector"] = eagle_selector_provenance(side_root)
    import sklearn
    import torch

    started = time.strftime("%FT%TZ", time.gmtime())
    for budget, seed, rep in reps:
        d = out_base / rep
        d.mkdir(parents=True, exist_ok=True)
        (d / "provenance.json").write_text(json.dumps({
            "representation_id": rep, "method": args.method, "reference": REFERENCES[args.method],
            "params": {"budget": budget, "seed": seed, "features": FEATURES.get(args.method),
                       "wsi_dir": str(args.wsi_dir) if args.wsi_dir else None, "side_cache": side,
                       "score_key": args.score_key if args.method in DEFAULT_SIDE else None,
                       "zoom": None if v2 or args.method not in DEFAULT_SIDE else args.zoom,
                       "reencoder": args.reencoder if args.method == "eagle" else None,
                       "ttis_n_clusters": args.ttis_n_clusters if args.method == "ttis" else None,
                       "selection_unit": "tile lattice step inferred per slide (tile_selection.lattice_step)"},
            "eaf": args.eaf, "representation_arm": "virchow2_tile_eaf" if args.reencoder == "virchow2_eaf" else EAF_ARM[args.eaf],
            "readout": args.readout, **readout_prov,
            "cache_key": args.cache_key, "tile_cache": str(read_root), "full_tile_cache": str(full_root),
            "pruned_tile_cache": str(pruned_root), "side_cache_dir": str(side_root) if side_root else None,
            "cohorts": cohorts, "limit": args.limit, "repo": git_state(),
            "versions": {"numpy": np.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__},
            "started": started, "selection_csv": "selection.csv"}, indent=2, default=str))

    wsis = wsi_index(args.wsi_dir) if args.method == "cluster_k" else {}
    t0 = time.time()
    for cohort in cohorts:
        sids = slide_ids(list_root, cohort)[: args.limit or None]
        for i, sid in enumerate(sids):
            todo = [(b, s, r) for b, s, r in reps if not output_is_complete(out_base / r / cohort / f"{sid}.npyd", SCHEMA)]
            src = slide_path(read_root, cohort, sid)
            if not todo or src is None:
                continue
            coords = read_array(src, "coords")  # v2: the low-res (score cache) coords
            tiles = None if v2 else read_array(src, "tile_embeddings")
            other = None if v2 or gpf else slide_path(pruned_root if args.eaf == "none" else full_root, cohort, sid)
            if other is not None and not np.array_equal(read_array(other, "coords"), coords):
                raise RuntimeError(f"coords of {sid} differ between {full_root} and {pruned_root}: selection would "
                                   "not be paired across eaf settings")
            side_path = slide_path(side_root, cohort, sid) if side_root else None
            if side_root is not None and side_path is None:
                print(f"WARNING: no side-cache entry for {cohort}/{sid}; skipped", file=sys.stderr)
                continue
            # v2: STAMP's grid is not an integer lattice; record the low-res footprint instead
            step = lowres_size_l0(side_path, args.lowres_size_l0) if v2 else ts.lattice_step(coords)
            memo: dict = {}
            wsi_path = wsis.get(sid) if args.method == "cluster_k" else None
            if args.method == "cluster_k" and wsi_path is None:
                print(f"WARNING: no WSI for {cohort}/{sid} under {args.wsi_dir}; skipped", file=sys.stderr)
                continue
            psl0 = args.patch_size_level0 or (None if v2 else step)  # TITAN patch_size_lv0 of this slide
            for budget, seed, rep in todo:
                row = {"cohort": cohort, "slide_id": sid, "n_tiles": len(coords), "lattice_step": step}
                ts0 = time.perf_counter()
                idx, n_low, n_low_sel = select_for_slide(args, args.method, budget, seed, coords, tiles, step, side_path, memo,
                                                         wsi_path)
                row.update(n_selected=len(idx), n_lowres=n_low, n_lowres_selected=n_low_sel,
                           select_s=round(time.perf_counter() - ts0, 4))
                emb = None
                if len(idx) == 0:
                    row["status"] = "skipped_empty_selection"
                else:
                    tr0 = time.perf_counter()
                    try:
                        emb = (readout(coords[idx], sid, side_path) if v2 else
                               readout(np.ascontiguousarray(tiles[idx]), np.ascontiguousarray(coords[idx]),
                                       *((psl0, budget, seed) if args.method in TOKEN_METHODS else
                                         (cohort, sid) if gpf else (psl0,))))
                        row["status"] = "complete"
                    except (ValueError, IndexError) as exc:  # known frozen-model limitations only
                        reason = skip_reason_for_exception(exc, len(idx))
                        if reason is None:
                            raise
                        row["status"] = f"skipped_{reason}"
                    row["readout_s"] = round(time.perf_counter() - tr0, 4)
                if emb is not None:
                    if not np.isfinite(emb).all():
                        raise RuntimeError(f"non-finite embedding {rep}/{cohort}/{sid}")
                    write_wsi_output_record(out_base / rep / cohort / f"{sid}.npyd", WSIOutputRecord(
                        slide_id=sid, slide_embedding=emb, coords=coords[idx], auxiliary={"selected_idx": idx},
                        metadata={"complete": True, "schema": SCHEMA, "representation": rep, "method": args.method,
                                  "n_tiles": int(len(coords)), "n_selected": int(len(idx)), "lattice_step": int(step),
                                  "titan_patch_size_level0": psl0,
                                  **getattr(readout, "last", {})}), storage_dtype="float32")
                sel_csv = out_base / rep / "selection.csv"
                new = not sel_csv.exists()
                with sel_csv.open("a", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=SELECTION_FIELDS)
                    if new:
                        w.writeheader()
                    w.writerow(row)
            if (i + 1) % 50 == 0:
                print(f"{cohort or '.'}: {i + 1}/{len(sids)} ({time.time() - t0:.0f}s)", flush=True)

    for _, _, rep in reps:
        p = out_base / rep / "provenance.json"
        prov = json.loads(p.read_text())
        rows = list(csv.DictReader((out_base / rep / "selection.csv").open())) if (out_base / rep / "selection.csv").exists() else []
        last = {(r["cohort"], r["slide_id"]): r for r in rows}  # last row per slide wins (resume)
        prov.update(finished=time.strftime("%FT%TZ", time.gmtime()), elapsed_s=round(time.time() - t0, 1),
                    n_slides_complete=sum(r["status"] == "complete" for r in last.values()),
                    n_slides_skipped=sum(r["status"] != "complete" for r in last.values()),
                    mean_selected_fraction=float(np.mean([int(r["n_selected"]) / max(1, int(r["n_tiles"]))
                                                          for r in last.values()])) if last else None)
        p.write_text(json.dumps(prov, indent=2, default=str))
        print(rep, {k: prov[k] for k in ("n_slides_complete", "n_slides_skipped", "mean_selected_fraction")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
