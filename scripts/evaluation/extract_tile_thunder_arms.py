#!/usr/bin/env python3
"""Extract frozen THUNDER embeddings for many evaluation arms in ONE pass over the images.

Evaluation-only. Two encoder kinds:

* ``--kind pruned``: a Tile-EAF encoder (``--pruned-checkpoint`` -> PrunedLoRAEncoder) and a list of
  arms (``--arm name:method:keep[:seed]`` and ``--lora-arm name:keep:checkpoint``) evaluated by
  ``src.models.tile.token_baselines.MultiArmTileEncoder`` on the same batches. The Full arm is the
  frozen base encoder (adapters disabled), exactly as in evaluate_tile_thunder.py.
* ``--kind plain``: one off-the-shelf encoder (``--plain-model``: THUNDER names such as phikon,
  phikon2, kaiko_vits16, or ``ctranspath`` / ``gigapath_flash``), one arm.

Embeddings are written as float32 .npy to ``--out-dir/<dataset>/<arm>/<split>.npy`` (a scratch
location, deleted after evaluation; never a canonical artefact) plus labels and per-arm metadata
(realised patch tokens, analytic GMACs per tile). Timing is never recorded: these runs execute on
shared GPUs. Resumable per dataset (``DONE`` marker).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

torch.multiprocessing.set_sharing_strategy("file_system")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.thunder_loaders import build_thunder_loaders, discover_thunder_datasets  # noqa: E402


def _autocast(device: torch.device, dtype: str):
    amp = torch.bfloat16 if dtype == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=amp, enabled=device.type == "cuda")


def parse_arm(text: str):
    from src.models.tile.token_baselines import ArmSpec

    parts = text.split(":")
    if len(parts) not in (3, 4):
        raise argparse.ArgumentTypeError(f"--arm expects name:method:keep[:seed], got {text!r}")
    seed = int(parts[3]) if len(parts) == 4 else 0
    return ArmSpec(name=parts[0], method=parts[1], keep_ratio=float(parts[2]), seed=seed)


def build_pruned(args, device):
    from src.evaluation.checkpoints import _load_student
    from src.models.tile.token_baselines import ArmSpec, MultiArmTileEncoder, arm_macs, keep_count

    ns = argparse.Namespace(pruned_checkpoint=args.pruned_checkpoint, forecaster_checkpoint=args.forecaster_checkpoint,
                            model_name=args.model_name)
    student, transform, model_name, config = _load_student(ns, device)
    arms = [ArmSpec("full", "full")] + [parse_arm(a) for a in args.arm]
    lora_states, lora_meta = {}, {}
    for spec in args.lora_arm:
        name, keep, path = spec.split(":", 2)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg = payload.get("config", {})
        if int(cfg.get("prune_layer", -1)) != int(config["prune_layer"]):
            raise ValueError(f"{path}: prune_layer {cfg.get('prune_layer')} != {config['prune_layer']}")
        if abs(float(cfg["keep_ratio"]) - float(keep)) > 1e-9:
            raise ValueError(f"{path}: keep_ratio {cfg['keep_ratio']} != requested {keep}")
        fck = payload.get("forecaster_checkpoint")
        if fck and Path(fck).name != Path(config["resolved_forecaster_checkpoint"]).name:
            raise ValueError(f"{path}: forecaster {fck} differs from the loaded one {config['resolved_forecaster_checkpoint']}")
        lora_states[name] = payload["trainable_state_dict"]
        lora_meta[name] = {"checkpoint": str(path), "keep_ratio": float(keep)}
        arms.append(ArmSpec(name, "eaf_lora", keep_ratio=float(keep), lora_key=name))
    engine = MultiArmTileEncoder(student, arms, lora_states=lora_states, base_seed=args.seed,
                                 group_arms=args.group_arms, max_group_rows=args.max_group_rows)
    n_patches = int(student.adapter.n_patches)
    meta = {}
    for arm in arms:
        k = n_patches if arm.method == "full" else keep_count(n_patches, arm.keep_ratio) + (1 if arm.method == "evit" else 0)
        meta[arm.name] = {
            "method": arm.method, "keep_ratio": arm.keep_ratio, "seed": arm.seed, "prune_layer": int(config["prune_layer"]),
            "nominal_patch_tokens": k, "n_patches": n_patches, "prefix_tokens": int(student.adapter.num_prefix_tokens),
            **arm_macs(student.adapter, prune_layer=int(config["prune_layer"]), n_patches=n_patches,
                       patch_tokens_after=k, method=arm.method, forecaster=student.forecaster, pooler=engine.pooler),
            **({"lora": lora_meta[arm.name]} if arm.name in lora_meta else {}),
        }
    info = {"model_name": model_name, "pruned_checkpoint": str(args.pruned_checkpoint),
            "forecaster_checkpoint": config["resolved_forecaster_checkpoint"], "config": {k: v for k, v in config.items()
                                                                                          if isinstance(v, (int, float, str))}}

    def run(images, batch_index):
        out = engine.forward_all(images, batch_index=batch_index)
        return {name: (o.embedding.float().cpu().numpy(), o.patch_tokens.float().cpu().numpy()) for name, o in out.items()}

    return run, transform, meta, info, engine, student


def build_plain(args, device):
    name = args.plain_model
    if name == "ctranspath":
        from src.wsi_pipeline.baseline_encoders import CTransPathAdapter

        adapter = CTransPathAdapter.from_default_weights(device=device)
        model, transform = adapter.model, adapter.transform

        def embed(images):
            return model(images)
    elif name == "gigapath_flash":
        from src.wsi_pipeline.baseline_external import _gigapath_flash_model

        model, transform, _ = _gigapath_flash_model()
        model = model.to(device).eval()

        def embed(images):
            out = model(images)
            return out[:, 0] if out.ndim == 3 else out
    else:
        from thunder.models.pretrained_models import get_model_from_name

        model, transform, get_embeddings = get_model_from_name(name, str(device))
        model = model.to(device).eval()

        def embed(images):
            return get_embeddings(images, model, pooled_emb=True)

    params = sum(p.numel() for p in model.parameters())
    meta = {name: {"method": "plain", "model": name, "params": int(params), **plain_macs(model, transform, device)}}

    def run(images, batch_index):
        with torch.inference_mode():
            emb = embed(images)
        return {name: (emb.float().cpu().numpy(), np.zeros(images.shape[0], dtype=np.float32))}

    return run, transform, meta, {"model_name": name}, None, model


def plain_macs(model, transform, device) -> dict:
    """fvcore MACs of one 224/448 tile (fvcore counts one 'flop' per multiply-accumulate)."""
    try:
        from fvcore.nn import FlopCountAnalysis
        from src.models.backbone_adapter import ThunderBackboneAdapter

        size = ThunderBackboneAdapter._infer_crop_size(transform) or 224
        x = torch.randn(1, 3, size, size, device=device)
        model.eval()
        with torch.no_grad():
            counter = FlopCountAnalysis(model, x)
            counter.set_op_handle("aten::scaled_dot_product_attention", _sdpa_handle)
            counter.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
            return {"gmacs": float(counter.total()) / 1e9, "gmacs_source": "fvcore", "input_size": int(size)}
    except Exception as exc:  # pragma: no cover - diagnostic only
        return {"gmacs": None, "gmacs_source": f"fvcore failed: {type(exc).__name__}: {exc}"[:200]}


def _sdpa_handle(inputs, outputs):
    from fvcore.nn.jit_handles import get_shape

    q = get_shape(inputs[0])
    k = get_shape(inputs[1])
    batch_heads = int(np.prod(q[:-2]))
    return batch_heads * q[-2] * k[-2] * q[-1] * 2


def _forward_safe(run, images, batch_index, device, log):
    """OOM-tolerant forward: split the batch in halves on CUDA OOM, wait and retry at size 1."""
    try:
        return run(images, batch_index)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if images.shape[0] == 1:
            log("OOM at batch size 1; sleeping 120 s before retrying (shared GPU)")
            time.sleep(120)
            return _forward_safe(run, images, batch_index, device, log)
        half = images.shape[0] // 2
        log(f"OOM at batch {images.shape[0]} -> splitting into {half}+{images.shape[0] - half}")
        a = _forward_safe(run, images[:half], batch_index, device, log)
        b = _forward_safe(run, images[half:], batch_index + 7_919_000, device, log)
        return {k: (np.concatenate([a[k][0], b[k][0]]), np.concatenate([a[k][1], b[k][1]])) for k in a}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=("pruned", "plain"), required=True)
    parser.add_argument("--base-data-folder", required=True)
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--pruned-checkpoint", type=Path)
    parser.add_argument("--forecaster-checkpoint", type=Path)
    parser.add_argument("--model-name")
    parser.add_argument("--arm", action="append", default=[], help="name:method:keep[:seed]")
    parser.add_argument("--lora-arm", action="append", default=[], help="name:keep:distillation_checkpoint")
    parser.add_argument("--plain-model")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--amp-dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group-arms", action="store_true", help="stack same-keep training-free arms in one forward")
    parser.add_argument("--max-group-rows", type=int, default=512)
    args = parser.parse_args()

    from src.utils import set_seed

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.kind == "pruned":
        run, transform, meta, info, _, _ = build_pruned(args, device)
    else:
        run, transform, meta, info, _, _ = build_plain(args, device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Several per-dataset processes may share one out-dir: arms.json is identical for all of them and is
    # replaced atomically; the per-invocation argv goes next to each dataset's outputs.
    arms_tmp = args.out_dir / f".arms.json.{os.getpid()}.tmp"
    arms_tmp.write_text(json.dumps({"arms": meta, "info": info}, indent=2, default=str) + "\n")
    arms_tmp.replace(args.out_dir / "arms.json")

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    datasets = args.dataset or discover_thunder_datasets(args.base_data_folder)
    log(f"arms={list(meta)} datasets={datasets}")
    for dataset in datasets:
        ddir = args.out_dir / dataset
        if (ddir / "DONE").exists():
            log(f"{dataset}: done, skipping")
            continue
        train_loader, val_loader, test_loader, class_names, n_classes = build_thunder_loaders(
            dataset, args.base_data_folder, transform, batch_size=args.batch_size, num_workers=args.num_workers,
            balanced_train=False)
        tokens_sum: dict[str, float] = {}
        counts: dict[str, int] = {}
        for split, loader in (("train", train_loader), ("val", val_loader), ("test", test_loader)):
            buffers: dict[str, list[np.ndarray]] = {}
            labels = []
            start = time.time()
            seen = 0
            for batch_index, (images, y) in enumerate(loader):
                images = images.to(device, non_blocking=True)
                with _autocast(device, args.amp_dtype):
                    out = _forward_safe(run, images, (zlib.crc32(f'{dataset}/{split}'.encode()) % 10_000) * 100_000 + batch_index, device, log)
                for name, (emb, tok) in out.items():
                    buffers.setdefault(name, []).append(emb)
                    tokens_sum[name] = tokens_sum.get(name, 0.0) + float(tok.sum())
                labels.append(y.numpy())
                seen += len(y)
                if batch_index % 200 == 0:
                    log(f"{dataset}/{split}: {seen}/{len(loader.dataset)} ({seen / max(time.time() - start, 1e-6):.0f} img/s, shared GPU; not a timing)")
            for name, chunks in buffers.items():
                (ddir / name).mkdir(parents=True, exist_ok=True)
                np.save(ddir / name / f"{split}.npy", np.concatenate(chunks).astype(np.float32))
            np.save(ddir / f"labels_{split}.npy", np.concatenate(labels).astype(np.int64))
            counts[split] = int(seen)
        total = sum(counts.values())
        (ddir / "meta.json").write_text(json.dumps({
            "dataset": dataset, "n_classes": int(n_classes), "class_names": list(class_names), "counts": counts,
            "mean_patch_tokens": {k: v / max(total, 1) for k, v in tokens_sum.items()},
        }, indent=2) + "\n")
        (ddir / "argv.json").write_text(json.dumps(sys.argv) + "\n")
        (ddir / "DONE").write_text("ok\n")
        log(f"{dataset}: DONE {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
