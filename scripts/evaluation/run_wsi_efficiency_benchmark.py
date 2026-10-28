#!/usr/bin/env python
"""Entrypoint for the wsi_efficiency_v1 compute-efficiency benchmark.

Compares 3 representation arms (FF/full_tile__full_wsi, EF/tile_eaf__full_wsi,
EE/eaf_final) on the fixed, unlabeled HISTAI holdout manifest built by
``build_wsi_efficiency_holdout.py``, under $EAF_WSI_ROOT/results/efficiency/
wsi_efficiency_v1/ (structurally separate from results/wsi_evaluation/).

--dry-run: resolves and prints the benchmark configuration (slides, arms,
checkpoints verified, expected outputs) without running inference.

Real run (wsi_baselines_v1 timing protocol): arms are
``full__<eaf>__<readout>`` / ``bl__<method>__<knob>__<eaf>__<readout>`` (legacy
FF/EF/EE and ``full_opt`` accepted), each under every ``--profiles`` entry
(``default`` = production fp16 autocast; ``opt`` = bf16 + forced fused SDPA +
merged LoRA + torch.compile of the tile encoder, applied to EVERY arm). Two
modes: ``compute`` (tiles pre-read into host memory, H2D + selector + tile
encoder + slide encoder timed) and ``read`` (same, tiles streamed from the WSI
by a DataLoader inside the timed window). Weights are loaded before timing.

  python scripts/ops/gpu_job.py --name eff_smoke --out-dir $EAF_WSI_ROOT/results/gpu_jobs/eff_smoke -- \
    python scripts/evaluation/run_wsi_efficiency_benchmark.py --run-name smoke_x --smoke --max-slides 2 \
      --arms FF EF EE bl__random_k__r0.10__none__titan --profiles default opt --measured-runs 2

A real (non --smoke) run refuses to start unless the GPU is idle (assert_gpu_is_free).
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

from src.wsi_pipeline.efficiency import (  # noqa: E402
    NATIVE_GRID_METHODS,
    PER_SLIDE_METRICS_FIELDS,
    PROFILES,
    REPRESENTATION_IDS,
    TIMING_EXTRA_FIELDS,
    ModelBank,
    TimingConfig,
    amp_dtype_for,
    is_eagle_lowres,
    parse_arm,
    run_arm_once,
    summarize_by_quartile,
    summarize_runs,
    assert_gpu_is_free,
    GPUBusyError,
    collect_environment_info,
    detect_flop_estimation_support,
    list_gpu_compute_processes,
    resolve_representation_arm,
    verify_checkpoint,
)


def _load_holdout_slide_ids(manifest_path: Path) -> list[str]:
    import csv

    with manifest_path.open(newline="", encoding="utf-8") as handle:
        return [row["slide_id"] for row in csv.DictReader(handle)]


def _git_commit() -> str | None:
    import subprocess

    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            .stdout.strip()
        )
    except Exception:
        return None


def build_dry_run_report(*, eaf_wsi_root: Path, holdout_manifest: Path, arms=(), check_gpu: bool = True,
                         out_dir: Path | None = None) -> dict:
    slide_ids = _load_holdout_slide_ids(holdout_manifest)

    timing_arms = list(arms)
    arms = {}
    for representation_id in REPRESENTATION_IDS:
        arm = resolve_representation_arm(representation_id, eaf_wsi_root=eaf_wsi_root)
        arm_report: dict = {
            "condition": arm.condition,
            "tile_backbone": arm.tile_backbone,
            "wsi_backbone": arm.wsi_backbone,
            "tile_retention_fixed": arm.tile_retention_fixed,
            "wsi_retention_fixed": arm.wsi_retention_fixed,
        }
        for label, path_str, sha in (
            ("tile_eaf", arm.tile_eaf_checkpoint, arm.tile_eaf_checkpoint_sha256),
            ("wsi_eaf", arm.wsi_eaf_checkpoint, arm.wsi_eaf_checkpoint_sha256),
        ):
            if path_str is None:
                arm_report[f"{label}_checkpoint"] = None
                continue
            path = Path(path_str)
            try:
                verified_sha = verify_checkpoint(path, sha)
                arm_report[f"{label}_checkpoint"] = {
                    "path": str(path),
                    "exists": True,
                    "sha256_verified": True,
                    "sha256": verified_sha,
                }
            except (FileNotFoundError, ValueError) as exc:
                arm_report[f"{label}_checkpoint"] = {
                    "path": str(path),
                    "exists": path.is_file(),
                    "sha256_verified": False,
                    "error": str(exc),
                }
        arms[representation_id] = arm_report

    output_root = out_dir or eaf_wsi_root / "results/wsi_baselines_v1/timing/<run_name>"
    expected_outputs = [
        str(output_root / name)
        for name in (
            "per_slide_metrics.csv",
            "summary.csv",
            "environment.json",
            "provenance.json",
            "timing_runs.csv",
            "latency_by_tiles.csv",
        )
    ]

    gpu_processes, gpu_status, gpu_error = [], "not_checked", None
    if check_gpu:  # CPU-only dry runs/tests never depend on nvidia-smi
        gpu_processes = list_gpu_compute_processes()
        try:
            assert_gpu_is_free()
            gpu_status = "free"
        except GPUBusyError as exc:
            gpu_status = "busy"
            gpu_error = str(exc)

    return {
        "benchmark_id": "wsi_efficiency_v1",
        "holdout_manifest": str(holdout_manifest),
        "n_slides": len(slide_ids),
        "slide_ids": slide_ids,
        "representation_arms": arms,
        "timing_arms": [vars(a) | {"key": a.key} for a in timing_arms],
        "timing_config": vars(TimingConfig()),
        "flop_estimation": detect_flop_estimation_support(),
        "expected_output_paths": expected_outputs,
        "gpu_collision_guard": {
            "status": gpu_status,
            "detected_processes": gpu_processes,
            "error": gpu_error,
        },
        "git_commit": _git_commit(),
        "environment": collect_environment_info(),
    }


DEFAULT_SLIDES_MANIFEST = "datasets/pretraining/histai_eaf_wsi_v1/manifests/conch_v15_complete_v1/slides.csv"


def load_slides(holdout_manifest: Path, slides_manifest: Path, *, max_slides: int = 0, slide_ids=None) -> list[dict]:
    """Holdout rows joined with the HISTAI manifest's raw_path / coords_path (ascending n_tiles order kept)."""
    import csv

    with slides_manifest.open(newline="", encoding="utf-8") as fh:
        paths = {r["slide_id"]: r for r in csv.DictReader(fh)}
    with holdout_manifest.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if slide_ids:
        rows = [r for r in rows if r["slide_id"] in set(slide_ids)]
    out = []
    for r in rows[: max_slides or None]:
        m = paths.get(r["slide_id"])
        if m is None:
            raise KeyError(f"{r['slide_id']} not in {slides_manifest}")
        out.append({**r, "raw_path": m["raw_path"], "coords_path": m["coords_path"]})
    return out


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_benchmark(args) -> int:
    import time

    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader, Subset

    from src.wsi_pipeline.patch_dataset import OpenSlideCoordinateDataset

    device = torch.device(args.device)
    gpu_check: dict = {"smoke": args.smoke}
    if device.type == "cuda":
        from src.wsi_pipeline.gpu_lock import guard_current_process_for_cuda

        gpu_check["project_guard"] = guard_current_process_for_cuda()
        gpu_check["compute_apps_at_start"] = list_gpu_compute_processes()
        if args.smoke:
            gpu_check["gpu_shared_during_run"] = bool(gpu_check["compute_apps_at_start"])
        else:
            assert_gpu_is_free(allow_pids=[str(os.getpid())])  # real timing only on an idle GPU
            gpu_check["gpu_shared_during_run"] = False

    arms = _expand_arms(args.arms, args.profiles)
    slides = load_slides(args.holdout_manifest, args.slides_manifest, max_slides=args.max_slides,
                         slide_ids=args.slide_ids)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    tc = TimingConfig(warmup_runs=args.warmup_runs, measured_runs=args.measured_runs)
    bank = ModelBank(eaf_wsi_root=args.eaf_wsi_root, device=device, hf_token=args.hf_token,
                     batch_size=args.batch_size, compile_tile_encoder=not args.no_compile)
    t0 = time.perf_counter()
    models, rows = {}, []
    for a in arms:  # all weights loaded before any timed window
        try:
            models[a.key] = bank.arm_models(a)
        except Exception as exc:  # gated / missing external weights: record the arm as skipped, keep the run
            if a.method == "full":
                raise
            rows.append({"representation": a.key, "arm": a.arm_id, "method": a.method, "knob": a.knob, "eaf": a.eaf,
                         "readout": a.readout, "profile": a.profile, "status": "skipped:" + " ".join(str(exc).split())[:300]})
            print(f"SKIP {a.key}: {exc}", flush=True)
    arms = [a for a in arms if a.key in models]
    load_s = time.perf_counter() - t0
    cuda = device.type == "cuda"
    resident_mb = torch.cuda.memory_allocated(device) / 2**20 if cuda else 0.0
    amp = {p: (amp_dtype_for(p) if cuda else None) for p in {a.profile for a in arms}}
    warm: dict = {}
    raw = []

    def dataset(slide, native=""):
        """native = a NATIVE_GRID_METHODS method: its own transform on the exact 2x2 split of the 20x tiles."""
        tf, size = bank._cache[("transform", native)] if native else (bank.transform, bank.input_size or 1)
        ds = OpenSlideCoordinateDataset(Path(slide["raw_path"]), Path(slide["coords_path"]), tf, output_size=size)
        if native:
            from src.wsi_pipeline.baseline_external import split_2x2

            ds.coords, ds.patch_size_level0 = split_2x2(ds.coords, ds.patch_size_level0)
        return ds

    def loader(ds, idx=None):
        return DataLoader(ds if idx is None else Subset(ds, [int(i) for i in idx]), batch_size=args.batch_size,
                          shuffle=False, num_workers=args.num_workers, pin_memory=cuda,
                          persistent_workers=False, prefetch_factor=4 if args.num_workers else None)

    for mode in args.modes:
        for si, slide in enumerate(slides):
            ds = dataset(slide)
            if ds.patch_size_level0 != bank.psl0:
                raise RuntimeError(f"{slide['slide_id']}: patch_size_level0={ds.patch_size_level0} != {bank.psl0}")
            coords = np.asarray(ds.coords)
            row_ctx = {**slide, "coords": coords}
            feeds: dict = {}  # grid ("" or native method) -> (batches_for, preread_s, coords); lazily, once per slide

            def feed(key="", ds0=ds, feeds=feeds, slide=slide):
                if key not in feeds:
                    ds = dataset(slide, key) if key else ds0
                    if mode == "compute":
                        t = time.perf_counter()
                        images = torch.cat([x for x, _ in loader(ds)])
                        images = images.pin_memory() if cuda else images

                        def batches_for(idx, images=images):
                            for i in range(0, len(idx), args.batch_size):
                                yield images[torch.as_tensor(idx[i:i + args.batch_size])]
                        feeds[key] = (batches_for, time.perf_counter() - t, np.asarray(ds.coords))
                    else:
                        feeds[key] = ((lambda idx, ds=ds: loader(ds, idx)), None, np.asarray(ds.coords))
                return feeds[key]
            for arm in arms:
                m = models[arm.key]
                # original EAGLE (and its Virchow2 Tile-EAF variant) re-encodes the pre-pass's own in-memory 2-MPP tiles: no 20x tile feed
                native = arm.method if arm.method in NATIVE_GRID_METHODS else ""
                batches_for, preread_s, arm_coords = ((None, None, coords) if is_eagle_lowres(arm.method, arm.knob)
                                                      else feed(native))
                call = lambda: run_arm_once(arm, m, coords=arm_coords, slide_row=row_ctx, batches_for=batches_for,  # noqa: E731
                                            device=device, amp_dtype=amp[arm.profile], patch_size_level0=bank.psl0,
                                            compute_only=mode == "compute")
                try:
                    if (arm.key, mode) not in warm:  # warm-up (+ torch.compile) on the first slide only
                        t = time.perf_counter()
                        for _ in range(tc.warmup_runs):
                            call()
                        warm[(arm.key, mode)] = time.perf_counter() - t
                    if cuda:
                        torch.cuda.reset_peak_memory_stats(device)
                    runs = [call() for _ in range(tc.measured_runs)]
                except (ValueError, IndexError, NotImplementedError) as exc:
                    rows.append({"slide_id": slide["slide_id"], "n_tiles": len(coords), "representation": arm.key,
                                 "arm": arm.arm_id, "method": arm.method, "knob": arm.knob, "eaf": arm.eaf,
                                 "readout": arm.readout, "profile": arm.profile, "mode": mode,
                                 "status": f"error:{type(exc).__name__}:{str(exc)[:200]}"})
                    print(f"[{mode}] {slide['slide_id']} {arm.key}: {rows[-1]['status']}", flush=True)
                    continue
                peak_a = (torch.cuda.max_memory_allocated(device) / 2**20 - resident_mb) if cuda else 0.0
                peak_r = torch.cuda.max_memory_reserved(device) / 2**20 if cuda else 0.0
                row = summarize_runs(runs, arm=arm, slide_id=slide["slide_id"], mode=mode,
                                     peak_alloc_mb=peak_a, peak_reserved_mb=peak_r)
                row["preread_seconds"] = preread_s
                if native:  # n_tiles stays the 20x tile count (comparable); n_tiles_encoded = 4x native tiles
                    row["n_tiles"] = len(coords)
                rows.append(row)
                raw += [{"slide_id": slide["slide_id"], "arm_key": arm.key, "mode": mode, "run_index": i, **r}
                        for i, r in enumerate(runs)]
                print(f"[{mode}] {si + 1}/{len(slides)} {slide['slide_id']} n={len(coords)} {arm.key}: "
                      f"{row['end_to_end_latency_seconds']:.3f}s (sel {row['selector_latency_seconds']:.3f} "
                      f"tile {row['tile_latency_seconds']:.3f} wsi {row['wsi_latency_seconds']:.3f})", flush=True)
            del feeds

    df = pd.DataFrame(rows)
    cols = list(PER_SLIDE_METRICS_FIELDS) + list(TIMING_EXTRA_FIELDS) + ["preread_seconds"]
    df = df.reindex(columns=cols + [c for c in df.columns if c not in cols])
    df.to_csv(out / "per_slide_metrics.csv", index=False)
    pd.DataFrame(raw).to_csv(out / "timing_runs.csv", index=False)
    ok = df[df["status"] == "ok"].copy()
    summary = summarize_timing(ok)
    summary.to_csv(out / "summary.csv", index=False)
    if len(ok):
        q = ok.assign(representation=ok["representation"] + "|" + ok["mode"])
        summarize_by_quartile(q, ["end_to_end_latency_seconds", "tile_latency_seconds", "wsi_latency_seconds",
                                  "peak_cuda_allocated_mb"]).to_csv(out / "latency_by_tiles.csv", index=False)
    env = collect_environment_info()
    if cuda:
        env["gpu_name"] = torch.cuda.get_device_name(device)
    (out / "environment.json").write_text(json.dumps(env, indent=2, default=str))
    (out / "provenance.json").write_text(json.dumps({
        "benchmark_id": "wsi_baselines_v1_timing", "run_name": out.name, "smoke": args.smoke,
        "label": "SMOKE (not a valid timing result)" if args.smoke else "full timing run",
        "git_commit": _git_commit(), "argv": sys.argv, "args": {k: str(v) for k, v in vars(args).items()},
        "holdout_manifest": str(args.holdout_manifest), "holdout_sha256": _sha256(args.holdout_manifest),
        "slides": [s["slide_id"] for s in slides], "arms": [a.key for a in arms],
        "profiles": PROFILES,
        "timing_config": vars(tc), "modes": args.modes,
        "mode_definitions": {
            "compute": "tiles read+transformed into host (pinned) memory before timing; timed = H2D + selector + tile encoder + slide encoder",
            "read": "timed window includes WSI tile reading/decoding by a DataLoader over the encoded tiles only "
                    "(OS page cache is warm after the warm-up/first repeat)"},
        "memory_convention": "peak_cuda_allocated_mb = peak above all resident model weights (weights_preloaded_forward_only); "
                             "peak_cuda_reserved_mb = absolute allocator reserve incl. weights",
        "selector_notes": "prepass (eagle, baseline_encoders.run_prepass; cluster_k, efficiency.cluster_k_prepass: "
                          "Yottixel mean RGB at 5x of every tile -> mosaic k-means): its own low-res WSI read is "
                          "excluded in compute mode (reported in selector_read_seconds) and included in read mode; "
                          "the pre-pass runs fp16 autocast in both profiles; eagle k<k>_virchow2 (original EAGLE) "
                          "re-encodes the k selected 2-MPP tiles already held by the pre-pass with Virchow2 (no re-read); "
                          "k<k>_virchow2eaf does the same with the Virchow2 Tile-EAF student",
        "weights_load_seconds": load_s, "resident_weights_mb": resident_mb,
        "warmup_seconds_incl_compile": {f"{k}|{m}": v for (k, m), v in warm.items()},
        "model_bank": bank.provenance, "gpu_check": gpu_check,
        "n_rows": len(df), "n_ok": int(len(ok)),
    }, indent=2, default=str))
    print(summary.to_string(index=False))
    print(f"wrote {out}")
    return 0


def _expand_arms(arm_texts, profiles):
    """``X@p`` / ``full_opt`` keep their profile; bare ids are expanded over ``profiles``."""
    arms, seen = [], set()
    for text in arm_texts:
        explicit = "@" in text or text == "full_opt"
        for p in (["default"] if explicit else profiles):
            a = parse_arm(text, default_profile=p)
            if a.key not in seen:
                seen.add(a.key)
                arms.append(a)
    return arms


def summarize_timing(ok):
    """Per (arm, profile, mode): median over slides of the per-slide medians, + speedups vs full / full_opt."""
    import pandas as pd

    if ok.empty:
        return pd.DataFrame()
    g = ok.groupby(["arm", "method", "knob", "eaf", "readout", "profile", "mode"], dropna=False)
    s = g.agg(n_slides=("slide_id", "nunique"),
              median_s_per_slide=("end_to_end_latency_seconds", "median"),
              p25_s=("end_to_end_latency_seconds", lambda v: v.quantile(0.25)),
              p75_s=("end_to_end_latency_seconds", lambda v: v.quantile(0.75)),
              median_selector_s=("selector_latency_seconds", "median"),
              median_tile_s=("tile_latency_seconds", "median"),
              median_wsi_s=("wsi_latency_seconds", "median"),
              median_tiles_encoded=("n_tiles_encoded", "median"),
              median_peak_alloc_mb=("peak_cuda_allocated_mb", "median")).reset_index()
    ref = s[(s["arm"] == "full__none__titan")].set_index(["profile", "mode"])["median_s_per_slide"]
    s["speedup_vs_full_same_profile"] = [ref.get((p, m), float("nan")) / t for p, m, t in
                                         zip(s["profile"], s["mode"], s["median_s_per_slide"])]
    s["speedup_vs_full_opt"] = [ref.get(("opt", m), float("nan")) / t for m, t in zip(s["mode"], s["median_s_per_slide"])]
    return s


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eaf-wsi-root", type=Path, default=Path(os.environ.get("EAF_WSI_ROOT", "")))
    parser.add_argument("--holdout-manifest", type=Path,
                        default=REPO_ROOT / "configs/registry/efficiency/wsi_efficiency_v1_holdout.csv")
    parser.add_argument("--slides-manifest", type=Path, default=None,
                        help=f"raw_path/coords_path source (default $EAF_WSI_ROOT/{DEFAULT_SLIDES_MANIFEST})")
    parser.add_argument("--arms", nargs="+", default=["FF", "EF", "EE"],
                        help="arm ids: FF EF EE full_opt full__<eaf>__<readout> bl__<method>__<knob>__<eaf>__<readout>, "
                             "optional @default/@opt suffix")
    parser.add_argument("--profiles", nargs="+", default=["default", "opt"], choices=["default", "opt"])
    parser.add_argument("--modes", nargs="+", default=["compute", "read"], choices=["compute", "read"])
    parser.add_argument("--max-slides", type=int, default=0)
    parser.add_argument("--slide-ids", nargs="+", default=None)
    parser.add_argument("--warmup-runs", type=int, default=TimingConfig.warmup_runs)
    parser.add_argument("--measured-runs", type=int, default=TimingConfig.measured_runs)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-compile", action="store_true", help="opt profile without torch.compile")
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="default $EAF_WSI_ROOT/results/wsi_baselines_v1/timing/<run-name>")
    parser.add_argument("--smoke", action="store_true",
                        help="allow a shared GPU; outputs are labelled SMOKE and are not valid timings")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the resolved benchmark configuration and exit. No GPU inference is run.")
    parser.add_argument("--skip-gpu-check", action="store_true", help="dry-run: do not query nvidia-smi")
    args = parser.parse_args(argv)

    if not str(args.eaf_wsi_root):
        parser.error("--eaf-wsi-root or $EAF_WSI_ROOT must be set")
    arms = _expand_arms(args.arms, args.profiles)
    if args.dry_run:
        report = build_dry_run_report(eaf_wsi_root=args.eaf_wsi_root, holdout_manifest=args.holdout_manifest,
                                      arms=arms, check_gpu=not args.skip_gpu_check and args.device != "cpu",
                                      out_dir=args.out_dir)
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
        return 0
    if not args.run_name and args.out_dir is None:
        parser.error("--run-name (or --out-dir) is required for a real run")
    args.slides_manifest = args.slides_manifest or args.eaf_wsi_root / DEFAULT_SLIDES_MANIFEST
    args.out_dir = args.out_dir or args.eaf_wsi_root / "results/wsi_baselines_v1/timing" / args.run_name
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error(f"{args.out_dir} exists and is not empty; pick a new --run-name")
    return run_benchmark(args)


if __name__ == "__main__":
    raise SystemExit(main())
