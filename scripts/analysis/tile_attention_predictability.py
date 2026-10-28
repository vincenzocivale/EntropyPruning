#!/usr/bin/env python3
"""Tile-level attention predictability on the frozen HISTAI validation tiles (analysis only, no training).

For one tile FM and every requested source layer l, compares two predictors of the final-layer target
(the Tile-EAF training target: CLS->patch attention of the last block, softmax over ALL keys, mean over
heads, renormalised over patches):

* ``eaf``  -- the trained Tile-EAF forecaster reading block l (when a checkpoint is given for l),
* ``raw``  -- the raw CLS->patch attention of block l itself (head mean, renormalised over patches),

with the training-script metrics (Spearman rho, top-10% recall, KL(target || prediction), all from
scripts/training/train_tile_eaf.py). The validation tiles are exactly those of the frozen forecaster
validation (load_wsi_manifest case-grouped split, val_fraction 0.10, split_seed 42; 128 WSIs x 16 tiles;
WSIBalancedBatchSampler(seed + 1) at epoch 0; resize_to = encoder input size).

``--register-diagnostics`` adds, for encoders with register tokens (UNI2-h: 8, Virchow2: 4), the share of
final-layer CLS attention that goes to registers / CLS / patches per head, and the forecaster/raw metrics
against alternative targets: per-head patch renormalisation (registers removed before averaging) and
head subsets selected by low register mass.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def spearman(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:  # == train_tile_eaf._spearman
    pred_rank = prediction.argsort(-1).argsort(-1).float()
    target_rank = target.argsort(-1).argsort(-1).float()
    pred_rank -= pred_rank.mean(-1, keepdim=True)
    target_rank -= target_rank.mean(-1, keepdim=True)
    den = torch.sqrt(pred_rank.square().sum(-1) * target_rank.square().sum(-1)).clamp_min(1e-8)
    return (pred_rank * target_rank).sum(-1) / den


def topk_recall(prediction: torch.Tensor, target: torch.Tensor, ratio: float) -> torch.Tensor:  # == _topk_recall
    count = max(1, int(round(prediction.shape[-1] * ratio)))
    pred_idx = prediction.topk(count, dim=-1).indices
    tgt_idx = target.topk(count, dim=-1).indices
    mask = torch.zeros_like(prediction, dtype=torch.bool)
    mask.scatter_(1, pred_idx, True)
    return mask.gather(1, tgt_idx).float().mean(dim=-1)


def kl_per_sample(log_pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """KL(target || pred) per sample (F.kl_div batchmean == mean of this)."""
    return (target * (target.clamp_min(1e-12).log() - log_pred)).sum(-1)


def cls_row(attn: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """[B, H, T] CLS-query attention (softmax over all keys) of a timm-style attention on its input."""
    b, t, c = x.shape
    qkv = attn.qkv(x).reshape(b, t, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
    q, k, _ = qkv.unbind(0)
    q = getattr(attn, "q_norm", nn.Identity())(q)
    k = getattr(attn, "k_norm", nn.Identity())(k)
    return ((q[:, :, :1].float() @ k.float().transpose(-2, -1)) * attn.scale).softmax(-1)[:, :, 0]


def renorm(p: torch.Tensor) -> torch.Tensor:
    return p / p.sum(-1, keepdim=True).clamp_min(1e-12)


class Accumulator:
    def __init__(self) -> None:
        self.values: dict[tuple, list[torch.Tensor]] = {}

    def add(self, key: tuple, rho, recall, kl) -> None:
        for name, v in (("rho", rho), ("recall10", recall), ("kl", kl)):
            self.values.setdefault(key + (name,), []).append(v.detach().float().cpu())

    def rows(self) -> list[dict]:
        out: dict[tuple, dict] = {}
        for key, chunks in self.values.items():
            *base, metric = key
            v = torch.cat(chunks)
            row = out.setdefault(tuple(base), dict(zip(("layer", "predictor", "target"), base)))
            row[metric] = float(v.mean())
            row[f"{metric}_sd"] = float(v.std())
            row["n_tiles"] = int(v.numel())
        return list(out.values())


def main() -> int:
    from src.wsi_pipeline.experiment_registry import add_experiment_arguments, prepare_experiment_run
    from src.wsi_pipeline.experiment_results import publish_run_summary

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_experiment_arguments(parser)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--forecaster", action="append", default=[], help="LAYER=checkpoint (repeatable)")
    parser.add_argument("--val-wsis", type=int, default=128)
    parser.add_argument("--val-tiles-per-wsi", type=int, default=16)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--exclude-cohort", nargs="*", default=["HISTAI-mixed", "HISTAI-skin-b2"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--slides-per-batch", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--register-diagnostics", action="store_true")
    parser.add_argument("--amp-dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--host", default="dune")
    args = parser.parse_args()

    from thunder.models.pretrained_models import get_model_from_name
    from src.data.wsi_tile_stream import build_online_tile_loaders, load_wsi_manifest
    from src.models import AttentionForecaster, ThunderBackboneAdapter
    from src.models.online_tile_eaf import unwrap_checkpoint_state
    from src.utils import set_seed

    run = prepare_experiment_run(args, family="tile_eaf", stage="analysis")
    set_seed(args.seed)
    device = torch.device("cuda")
    backbone, transform, _ = get_model_from_name(args.model_name, str(device))
    backbone = backbone.to(device).eval()
    adapter = ThunderBackboneAdapter(backbone, transform=transform)
    prefix = adapter.num_prefix_tokens
    blocks = adapter.get_blocks()
    last = adapter.n_blocks - 1
    forecasters = {}
    for spec in args.forecaster:
        layer, path = spec.split("=", 1)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg = payload.get("config", payload.get("args", {}))
        if cfg.get("source_layer") is not None and int(cfg["source_layer"]) != int(layer):
            raise ValueError(f"{path}: source_layer {cfg['source_layer']} != {layer}")
        model = AttentionForecaster(embed_dim=adapter.embed_dim, hidden=int(cfg.get("hidden", 256)),
                                    n_heads=int(cfg.get("n_heads", 4)), n_layers=int(cfg.get("n_layers", 2)),
                                    dropout=0.0)
        model.load_state_dict(unwrap_checkpoint_state(payload), strict=True)
        forecasters[int(layer)] = model.to(device).eval()

    split = load_wsi_manifest(args.manifest, args.data_root, val_fraction=args.val_fraction,
                              split_seed=args.split_seed, exclude_cohorts=args.exclude_cohort)
    _, val_loader, _, val_sampler = build_online_tile_loaders(
        split, transform, batch_size=args.batch_size, slides_per_batch=args.slides_per_batch,
        train_slides_per_epoch=args.slides_per_batch, train_tiles_per_slide=1,
        val_slides_per_epoch=args.val_wsis, val_tiles_per_slide=args.val_tiles_per_wsi,
        num_workers=args.num_workers, prefetch_factor=2, slide_cache_size=20, openslide_cache_bytes=256 * 2**20,
        cohort_balance_power=0.5, seed=args.seed, resize_to=adapter.input_size)
    val_sampler.set_epoch(0)

    capture: dict[str, torch.Tensor] = {}
    handles = []
    for layer in sorted(set(args.layers) | {last}):
        def pre_hook(module, inputs, _layer=layer):
            capture[f"attn{_layer}"] = cls_row(module, inputs[0])

        handles.append(blocks[layer].attn.register_forward_pre_hook(pre_hook))
    for layer in args.layers:
        def out_hook(_m, _i, output, _layer=layer):
            capture[f"tok{_layer}"] = output[:, prefix:].detach()

        handles.append(blocks[layer].register_forward_hook(out_hook))

    acc = Accumulator()
    head_mass: dict[str, list] = {"cls": [], "reg": [], "patch": []}
    per_head_rho: list[torch.Tensor] = []
    per_head_rho_raw: dict[int, list] = {}
    n_seen = 0
    amp = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    with torch.no_grad(), torch.autocast("cuda", dtype=amp):
        for images, _ in val_loader:
            images = images.to(device, non_blocking=True)
            capture.clear()
            backbone.forward_features(images) if hasattr(backbone, "forward_features") else backbone(images)
            final = capture[f"attn{last}"]  # [B,H,T]
            target = renorm(final[:, :, prefix:].mean(1))
            targets = {"default": target}
            if args.register_diagnostics:
                targets["perhead"] = renorm(renorm(final[:, :, prefix:]).mean(1))
                head_mass["cls"].append(final[:, :, 0].cpu())
                head_mass["reg"].append(final[:, :, 1:prefix].sum(-1).cpu())
                head_mass["patch"].append(final[:, :, prefix:].sum(-1).cpu())
            for layer in args.layers:
                raw = renorm(capture[f"attn{layer}"][:, :, prefix:].mean(1))
                preds = {"raw": (raw, raw.clamp_min(1e-12).log())}
                if layer in forecasters:
                    logits = forecasters[layer](capture[f"tok{layer}"]).float()
                    preds["eaf"] = (logits, logits.log_softmax(-1))
                for pname, (score, logp) in preds.items():
                    for tname, tgt in targets.items():
                        acc.add((layer, pname, tname), spearman(score, tgt), topk_recall(score, tgt, 0.1),
                                kl_per_sample(logp, tgt))
                if args.register_diagnostics:
                    heads = renorm(final[:, :, prefix:])  # [B,H,N]
                    per_head_rho_raw.setdefault(layer, []).append(torch.stack(
                        [spearman(raw, heads[:, h]) for h in range(heads.shape[1])], 1).cpu())
                    if layer in forecasters and layer == min(forecasters):
                        logits = forecasters[layer](capture[f"tok{layer}"]).float()
                        per_head_rho.append(torch.stack([spearman(logits, heads[:, h]) for h in range(heads.shape[1])], 1).cpu())
            n_seen += images.shape[0]
    for h in handles:
        h.remove()

    rows = acc.rows()
    diagnostics = {}
    if args.register_diagnostics:
        mass = {k: torch.cat(v).float().mean(0).tolist() for k, v in head_mass.items()}  # per head
        diagnostics = {"final_layer": last, "prefix_tokens": prefix, "register_tokens": prefix - 1,
                       "cls_attention_mass_per_head": mass,
                       "mean_register_mass": float(np.mean(mass["reg"])), "mean_patch_mass": float(np.mean(mass["patch"]))}
        if per_head_rho:
            r = torch.cat(per_head_rho).mean(0)
            diagnostics["eaf_rho_vs_each_head"] = {"layer": min(forecasters), "rho": r.tolist()}
        diagnostics["raw_rho_vs_each_head"] = {str(l): torch.cat(v).mean(0).tolist() for l, v in per_head_rho_raw.items()}
        # head-subset targets: heads whose register mass is below a threshold (computed post hoc from the means)
        diagnostics["low_register_heads_lt_0.5"] = [i for i, m in enumerate(mass["reg"]) if m < 0.5]
    out = run.result_dir
    fields = ["layer", "predictor", "target", "rho", "rho_sd", "recall10", "recall10_sd", "kl", "kl_sd", "n_tiles"]
    with (out / "results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["target"], r["layer"], r["predictor"])))
    (out / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    publish_run_summary(run=run, args=args, summary={
        "output_csv": str(out / "results.csv"), "n_tiles": n_seen, "rows": rows, "diagnostics": diagnostics,
        "val_slides": len(split["val"]), "host": args.host,
        "note": "metrics as in train_tile_eaf.py; target = final-block CLS attention (head mean, patch-renormalised)"})
    print(json.dumps({"n_tiles": n_seen, "rows": rows}, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
