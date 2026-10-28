#!/usr/bin/env python3
"""Extract THUNDER embeddings for the HAC-ToMe competitor (per-block ToMe + S-HAC) -- EVALUATION ONLY.

Same output layout as ``extract_tile_thunder_arms.py`` (``<out>/<dataset>/<arm>/<split>.npy``, labels,
``meta.json``, ``arms.json``, ``DONE``) so ``evaluate_tile_thunder_arms.py`` scores it unchanged.

* The tile encoder is the frozen base of the Tile-EAF student (``--pruned-checkpoint``; LoRA adapters
  DISABLED), i.e. exactly the Full arm of the D1 baselines.
* Arms: ``--arm name:mode:r`` with mode ``shac`` (S-HAC) or ``tome`` (same merging, proportional attention
  only = the paper's "Prop Attn" control). See ``src/models/tile/hac_tome.py``.
* S-HAC calibration (label-free, once per r, shared by every dataset): ``--calib-per-dataset`` images drawn
  uniformly (seeded) from the TRAIN split of every calibration dataset; labels are never read. Saved to
  ``--calib-dir/shac_r<r>.pt`` with the exact image list, and reused if present.
* ``--link-from DIR --link-arm full --link-arm lora_k15`` symlinks already extracted arms (same loaders,
  same order; labels are checked to be identical) instead of recomputing them.

Timing is never recorded (shared GPUs).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.multiprocessing.set_sharing_strategy("file_system")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.thunder_loaders import build_thunder_loaders, discover_thunder_datasets  # noqa: E402


def _arms_module():
    spec = importlib.util.spec_from_file_location("_extract_arms", ROOT / "scripts/evaluation/extract_tile_thunder_arms.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_arm(text: str) -> tuple[str, str, int]:
    parts = text.split(":")
    if len(parts) != 3 or parts[1] not in ("shac", "tome"):
        raise argparse.ArgumentTypeError(f"--arm expects name:shac|tome:r, got {text!r}")
    return parts[0], parts[1], int(parts[2])


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-data-folder", required=True)
    p.add_argument("--dataset", action="append")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--pruned-checkpoint", type=Path, required=True)
    p.add_argument("--forecaster-checkpoint", type=Path)
    p.add_argument("--model-name")
    p.add_argument("--arm", action="append", type=parse_arm, required=True)
    p.add_argument("--symmetric", action="store_true", help="use both q(src)k(dst) and q(dst)k(src) (official: no)")
    p.add_argument("--calib-dir", type=Path, required=True)
    p.add_argument("--calib-dataset", action="append", help="default: every THUNDER dataset")
    p.add_argument("--calib-per-dataset", type=int, default=256)
    p.add_argument("--calib-only", action="store_true")
    p.add_argument("--link-from", type=Path)
    p.add_argument("--link-arm", action="append", default=[])
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--amp-dtype", choices=("bf16", "fp16"), default="bf16")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-batches", type=int, default=0, help="smoke only: stop every split after N batches")
    args = p.parse_args()

    from src.evaluation.checkpoints import _load_student
    from src.models.tile import hac_tome as ht
    from src.models.tile.supervised_oracles import measure_gmacs
    from src.utils import set_seed

    set_seed(args.seed)
    arms_mod = _arms_module()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ns = argparse.Namespace(pruned_checkpoint=args.pruned_checkpoint, forecaster_checkpoint=args.forecaster_checkpoint,
                            model_name=args.model_name)
    student, transform, model_name, config = _load_student(ns, device)
    student.eval()
    student.backbone.disable_adapter_layers()  # frozen base encoder == the Full arm (never re-enabled here)
    encoders = {name: ht.HACToMeEncoder(student.backbone, student.adapter, r=r, mode=mode, symmetric=args.symmetric).to(device)
                for name, mode, r in args.arm}
    size = int(student.adapter.input_size or 224)

    # -- calibration (label-free) ------------------------------------------------------------------
    args.calib_dir.mkdir(parents=True, exist_ok=True)
    calib_sets = args.calib_dataset or discover_thunder_datasets(args.base_data_folder)
    for name, enc in encoders.items():
        if enc.mode != "shac":
            continue
        path = args.calib_dir / f"shac_r{enc.r}{'_sym' if args.symmetric else ''}.pt"
        if path.exists():
            enc.load_calibration(torch.load(path, map_location="cpu", weights_only=False)["state"])
            log(f"{name}: calibration loaded from {path}")
            continue
        rng = np.random.default_rng(args.seed)
        used = []
        start = time.time()
        for dataset in calib_sets:
            train_loader, *_ = build_thunder_loaders(dataset, args.base_data_folder, transform,
                                                     batch_size=args.batch_size, num_workers=args.num_workers)
            ds = train_loader.dataset
            idx = np.sort(rng.choice(len(ds), size=min(args.calib_per_dataset, len(ds)), replace=False))
            loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx.tolist()), batch_size=args.batch_size,
                                                 shuffle=False, num_workers=args.num_workers)
            for images, _labels in loader:  # labels are never used
                with arms_mod._autocast(device, args.amp_dtype):
                    enc.calibrate(images.to(device, non_blocking=True))
            used.append({"dataset": dataset, "split": "train", "indices": idx.tolist()})
            log(f"{name}: calibrated on {dataset} ({len(idx)} images)")
        state = enc.calibration_state()
        torch.save({"state": state, "images": used, "model_name": model_name, "seed": args.seed,
                    "amp_dtype": args.amp_dtype, "seconds": time.time() - start,
                    "note": "label-free S-HAC calibration (train splits, labels unused)"}, path)
        log(f"{name}: calibration saved to {path}; E[D] block-mean per head = "
            f"{enc.distortion()[1:].mean(0).tolist()}")
    if args.calib_only:
        return 0

    # -- per-arm metadata ---------------------------------------------------------------------------
    meta: dict[str, dict] = {}
    n_patches = int(student.adapter.n_patches)
    for name, enc in encoders.items():
        try:
            fv = measure_gmacs(enc, size, device, trunk=student.adapter.model)
        except Exception as exc:  # pragma: no cover - diagnostic only
            fv = {"gmacs": None, "gmacs_source": f"fvcore failed: {type(exc).__name__}: {exc}"[:200]}
        an = ht.analytic_gmacs(enc)
        meta[name] = {
            "method": f"hac_{enc.mode}", "mode": enc.mode, "r": enc.r, "schedule": enc.schedule,
            "symmetric": enc.symmetric, "keep_ratio": "", "prune_layer": "all (per-block merging)",
            "n_patches": n_patches, "prefix_tokens": enc.prefix,
            "nominal_patch_tokens": round(an["mean_patch_tokens_attn"], 2),
            "gmacs": an["gmacs_analytic"], "scorer_gmacs": an["scorer_gmacs"],
            "gmacs_fvcore": fv.get("gmacs"), "gmacs_fvcore_source": fv.get("gmacs_source"),
            "training_free": True, "label_free": True,
            "calibration": None if enc.mode == "tome" else str(args.calib_dir / f"shac_r{enc.r}{'_sym' if args.symmetric else ''}.pt"),
            "paper": "Ichikawa et al., WACV 2026", "code": "github.com/ychikawa/HAC-ToMe@fe41cba9",
        }
        log(f"{name}: analytic {an['gmacs_analytic']:.1f} GMACs, fvcore {fv.get('gmacs')}")
    link_meta = {}
    if args.link_arm:
        src_arms = json.loads((args.link_from / "arms.json").read_text())["arms"]
        for name in args.link_arm:
            link_meta[name] = {**src_arms[name], "linked_from": str(args.link_from / "<dataset>" / name)}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp = args.out_dir / f".arms.json.{os.getpid()}.tmp"
    tmp.write_text(json.dumps({"arms": {**link_meta, **meta},
                               "info": {"model_name": model_name, "pruned_checkpoint": str(args.pruned_checkpoint),
                                        "encoder": "frozen base (LoRA adapters disabled)"}}, indent=2) + "\n")
    tmp.replace(args.out_dir / "arms.json")

    def run(images, batch_index):
        with torch.no_grad():
            return {name: (enc(images).float().cpu().numpy(), np.zeros(images.shape[0], dtype=np.float32))
                    for name, enc in encoders.items()}

    datasets = args.dataset or discover_thunder_datasets(args.base_data_folder)
    for dataset in datasets:
        ddir = args.out_dir / dataset
        if (ddir / "DONE").exists():
            log(f"{dataset}: done, skipping")
            continue
        loaders = build_thunder_loaders(dataset, args.base_data_folder, transform, batch_size=args.batch_size,
                                        num_workers=args.num_workers, balanced_train=False)
        train_loader, val_loader, test_loader, class_names, n_classes = loaders
        counts = {}
        for split, loader in (("train", train_loader), ("val", val_loader), ("test", test_loader)):
            buffers: dict[str, list] = {}
            labels, seen, start = [], 0, time.time()
            for bi, (images, y) in enumerate(loader):
                if args.max_batches and bi >= args.max_batches:
                    break
                images = images.to(device, non_blocking=True)
                with arms_mod._autocast(device, args.amp_dtype):
                    out = arms_mod._forward_safe(run, images, bi, device, log)
                for name, (emb, _) in out.items():
                    buffers.setdefault(name, []).append(emb)
                labels.append(y.numpy())
                seen += len(y)
                if bi % 200 == 0:
                    log(f"{dataset}/{split}: {seen}/{len(loader.dataset)} ({seen / max(time.time() - start, 1e-6):.0f} img/s, shared GPU; not a timing)")
            for name, chunks in buffers.items():
                (ddir / name).mkdir(parents=True, exist_ok=True)
                np.save(ddir / name / f"{split}.npy", np.concatenate(chunks).astype(np.float32))
            np.save(ddir / f"labels_{split}.npy", np.concatenate(labels).astype(np.int64))
            counts[split] = int(seen)
        for name in args.link_arm:
            src = args.link_from / dataset
            for split in ("train", "val", "test"):
                if not np.array_equal(np.load(src / f"labels_{split}.npy"), np.load(ddir / f"labels_{split}.npy")):
                    raise RuntimeError(f"{dataset}/{split}: labels differ from {src}; cannot link {name}")
            if not (ddir / name).exists():
                (ddir / name).symlink_to((src / name).resolve(), target_is_directory=True)
        mean_tokens = {name: m["nominal_patch_tokens"] for name, m in meta.items()}
        if args.link_arm:
            src_meta = json.loads((args.link_from / dataset / "meta.json").read_text())["mean_patch_tokens"]
            mean_tokens.update({name: src_meta.get(name, "") for name in args.link_arm})
        (ddir / "meta.json").write_text(json.dumps({
            "dataset": dataset, "n_classes": int(n_classes), "class_names": list(class_names), "counts": counts,
            "mean_patch_tokens": mean_tokens,
            "mean_patch_tokens_note": "HAC arms: mean over the 24 blocks of patch tokens entering attention",
        }, indent=2) + "\n")
        (ddir / "argv.json").write_text(json.dumps(sys.argv) + "\n")
        if not args.max_batches:
            (ddir / "DONE").write_text("ok\n")
        log(f"{dataset}: DONE {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
