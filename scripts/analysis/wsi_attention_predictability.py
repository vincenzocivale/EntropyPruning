#!/usr/bin/env python3
"""WSI-level attention predictability on the WSI-EAF forecaster validation slides (analysis only, no training).

Companion of scripts/analysis/tile_attention_predictability.py for the slide encoder (TITAN). Target: the WSI-EAF
training target, i.e. the final-block global->tiles attention mass share of the Full TITAN (head mean, aligned to the
Tile-EAF-pruned bag by coords, renormalised over tiles). Predictors, for every requested source block l:

* ``eaf``        -- the trained WSI-EAF forecaster reading TITAN's hidden state after block l (when a checkpoint is given),
* ``raw_pruned`` -- the raw global->tiles attention of block l of TITAN run on the Tile-EAF-pruned bag (what is
                    available at inference, same input stream as the forecaster),
* ``raw_full``   -- the raw block-l attention of the Full TITAN (reference only: not available at inference).

Slides are exactly the forecaster validation split (build_manifest + assign_splits with the checkpoint's own
train/validation fractions and split_seed). Metrics as in scripts/training/train_wsi_eaf.py (Spearman rho, top-k
recall, KL(target || prediction)); recall reported at 0.10, 0.15 and 0.20 of the tiles.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.analysis.tile_attention_predictability import kl_per_sample, renorm, spearman, topk_recall  # noqa: E402

RATIOS = (0.10, 0.15, 0.20)


class Accumulator:
    def __init__(self) -> None:
        self.values: dict[tuple, list[float]] = {}

    def add(self, key: tuple, metrics: dict[str, float]) -> None:
        for name, v in metrics.items():
            self.values.setdefault(key + (name,), []).append(v)

    def rows(self) -> list[dict]:
        out: dict[tuple, dict] = {}
        for key, vals in self.values.items():
            *base, metric = key
            v = torch.tensor(vals, dtype=torch.float64)
            row = out.setdefault(tuple(base), dict(zip(("layer", "predictor"), base)))
            row[metric] = float(v.mean())
            row[f"{metric}_sd"] = float(v.std())
            row["n_slides"] = int(v.numel())
        return list(out.values())


def metrics(score: torch.Tensor, log_pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    s, t = score[None].float(), target[None].float()
    out = {"rho": float(spearman(s, t)), "kl": float(kl_per_sample(log_pred[None].float(), t))}
    for r in RATIOS:
        out[f"recall{int(r * 100)}"] = float(topk_recall(s, t, r))
    return out


def main() -> int:
    from src.data.wsi.wsi_forecaster_dataset import (
        WSIForecasterDataset, WSIForecasterManifestConfig, assign_splits, build_attention_manifest_csv, build_manifest)
    from src.models.wsi.dense_forecaster import WSIDenseForecaster, WSIDenseForecasterALiBi
    from src.wsi_pipeline.experiment_registry import add_experiment_arguments, prepare_experiment_run
    from src.wsi_pipeline.experiment_results import publish_run_summary

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_experiment_arguments(parser)
    parser.add_argument("--forecaster", action="append", default=[], help="LAYER=checkpoint (repeatable)")
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--max-slides", type=int, default=0, help="0 = whole validation split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--host", default="hal")
    args = parser.parse_args()

    run = prepare_experiment_run(args, family="wsi_eaf", stage="analysis")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    forecasters, cfg = {}, None
    for spec in args.forecaster:
        layer, path = spec.split("=", 1)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        c = payload["args"]
        if int(c["titan_hidden_layer"]) != int(layer) or c["input_source"] != "titan_hidden":
            raise ValueError(f"{path}: hidden layer {c['titan_hidden_layer']} / {c['input_source']} != {layer}")
        if cfg is not None and any(c[k] != cfg[k] for k in ("source_wsi_root", "teacher_wsi_root", "split_seed",
                                                            "train_fraction", "validation_fraction", "tile_input_root")):
            raise ValueError(f"{path}: data/split config differs from the other forecasters")
        cfg = c
        model_cls = WSIDenseForecasterALiBi if c["architecture"] == "dense_alibi" else WSIDenseForecaster
        model = model_cls(embed_dim=payload["model"]["input_proj.weight"].shape[1], hidden=int(c["hidden"]),
                          n_heads=int(c["n_heads"]), n_layers=int(c["n_layers"]), dropout=0.0)
        model.load_state_dict(payload["model"], strict=True)
        forecasters[int(layer)] = (model.to(device).eval(), c["architecture"] == "dense_alibi")
    if cfg is None:
        raise SystemExit("at least one --forecaster is required (it fixes the data roots and the split)")

    base = WSIForecasterManifestConfig(
        tile_input_root=Path(cfg["tile_input_root"]), source_wsi_root=Path(cfg["source_wsi_root"]),
        teacher_wsi_root=Path(cfg["teacher_wsi_root"]), attention_key=cfg["attention_key"], target_layer=cfg["target_layer"],
        cohorts=tuple(cfg["cohorts"]) if cfg.get("cohorts") else None,
        exclude_cohorts=tuple(cfg["exclude_cohort"]) if cfg.get("exclude_cohort") else None)
    table = assign_splits(build_manifest(replace(base, hidden_layer=min(forecasters))),
                          train_fraction=cfg["train_fraction"], validation_fraction=cfg["validation_fraction"],
                          seed=cfg["split_seed"])
    out = run.result_dir
    # the "teacher" path column decides where the attention is read from: a second table points it at the pruned cache
    pruned_table = table.copy()
    pruned_table["teacher_wsi_path"] = pruned_table["source_wsi_path"]
    manifests = {}
    for name, tab in (("full", table), ("pruned", pruned_table)):
        manifests[name] = (tab, out / f"attention_manifest_{name}.csv")
        build_attention_manifest_csv(tab, manifests[name][1])

    def dataset(name: str, target_layer: int, hidden_layer: int | None) -> WSIForecasterDataset:
        tab, path = manifests[name]
        return WSIForecasterDataset(tab, attention_manifest_path=path, split="validation",
                                    config=replace(base, target_layer=target_layer, hidden_layer=hidden_layer))

    target_ds = dataset("full", cfg["target_layer"], min(forecasters))
    raw_ds = {(name, l): dataset(name, l, min(forecasters)) for name in ("full", "pruned") for l in args.layers}
    src_ds = {l: dataset("full", cfg["target_layer"], l) for l in forecasters}
    n = len(target_ds) if args.max_slides <= 0 else min(args.max_slides, len(target_ds))

    acc = Accumulator()
    skipped = []
    with torch.no_grad():
        for i in range(n):
            _, coords, target, slide_id = target_ds[i]
            try:
                for (name, l), ds in raw_ds.items():
                    _, c_raw, raw, sid = ds[i]
                    if sid != slide_id or not torch.equal(c_raw, coords):
                        raise RuntimeError(f"raw {name} block {l} misaligned on {slide_id}")
                    raw = renorm(raw.clamp_min(0.0))
                    acc.add((l, f"raw_{name}"), metrics(raw, raw.clamp_min(1e-12).log(), target))
                for l, (model, alibi) in forecasters.items():
                    feats, c_src, t_src, sid = src_ds[l][i]
                    if sid != slide_id or not torch.equal(c_src, coords) or not torch.allclose(t_src, target):
                        raise RuntimeError(f"forecaster input block {l} misaligned on {slide_id}")
                    x = feats[None].to(device)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        logits = model(x, coords[None].to(device)) if alibi else model(x)
                    logits = logits[0].float().cpu()
                    acc.add((l, "eaf"), metrics(logits, logits.log_softmax(-1), target))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                skipped.append(slide_id)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{n} slides", flush=True)

    rows = sorted(acc.rows(), key=lambda r: (r["layer"], r["predictor"]))
    fields = ["layer", "predictor", "rho", "rho_sd"] + [f"{m}{s}" for r in RATIOS for m in (f"recall{int(r * 100)}",)
                                                        for s in ("", "_sd")] + ["kl", "kl_sd", "n_slides"]
    with (out / "results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    publish_run_summary(run=run, args=args, summary={
        "output_csv": str(out / "results.csv"), "n_slides": n, "skipped_oom": skipped, "rows": rows,
        "host": args.host, "split": {k: cfg[k] for k in ("split_seed", "train_fraction", "validation_fraction")},
        "note": "target = Full TITAN final-block global->tiles mass share (head mean), aligned to the pruned bag; "
                "raw_pruned = TITAN on Tile-EAF-pruned input, raw_full = Full TITAN (reference)"})
    print(json.dumps({"n_slides": n, "skipped_oom": len(skipped), "rows": rows}, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
