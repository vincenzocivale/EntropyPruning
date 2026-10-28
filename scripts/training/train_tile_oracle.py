#!/usr/bin/env python3
"""Train one SUPERVISED token-reduction oracle on ONE THUNDER task (uses that task's TRAIN LABELS).

Evaluation-only upper bound (AGENTS.md: supervised methods only as explicitly labelled oracles). Never part
of the EAF recipe. See src/models/tile/supervised_oracles.py and docs/supervised_oracles.md.

Pipeline per (experiment / variant / seed, dataset):
  1. teacher head: class-balanced linear head fitted on FULL frozen CONCH v1.5 embeddings of (a subset of)
     the train split, weight decay selected on val balanced accuracy (stands in for the paper's pretrained
     classifier head);
  2. oracle training with the paper's native recipe (DynamicViT: LoRA + predictors + head, distillation
     from the full model; EViT: LoRA + head, keep-rate warm-up; DiffRate: frozen backbone + head, only the
     per-layer rate proxies learn under the FLOP-target loss);
  3. checkpoint selection on val balanced accuracy of the oracle's own head (DiffRate: only states whose
     analytic GMACs are within 2% of the target);
  4. export of frozen embeddings (``full`` + the oracle arm) in the extract_tile_thunder_arms.py layout so
     that scripts/evaluation/evaluate_tile_thunder_arms.py scores them with the THUNDER probe suite;
     fvcore GMACs per tile of the selected oracle go to arms.json.

``--smoke`` bypasses the registry (output only under --smoke-dir, never canonical) for a short GPU check.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.multiprocessing.set_sharing_strategy("file_system")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.thunder_loaders import build_thunder_loaders  # noqa: E402


def _autocast(device: torch.device, dtype: str):
    amp = torch.bfloat16 if dtype == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=amp, enabled=device.type == "cuda")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def balanced_accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    classes = np.unique(y)
    return float(np.mean([(pred[y == c] == c).mean() for c in classes]))


def fit_linear_head(xtr, ytr, xva, yva, n_classes, *, steps=500, lr=1e-2, wds=(0.0, 1e-4, 1e-3, 1e-2)):
    """Class-balanced softmax regression on raw embeddings; wd chosen on val balanced accuracy."""
    counts = torch.bincount(ytr, minlength=n_classes).float().clamp_min(1)
    weight = (counts.sum() / (n_classes * counts)).to(xtr.device)
    best = None
    for wd in wds:
        torch.manual_seed(0)
        head = nn.Linear(xtr.shape[1], n_classes).to(xtr.device)
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(head(xtr), ytr, weight=weight).backward()
            opt.step()
        with torch.no_grad():
            ba = balanced_accuracy(head(xva).argmax(1).cpu().numpy(), yva.cpu().numpy())
        if best is None or ba > best[0]:
            best = (ba, wd, copy.deepcopy(head.state_dict()))
    return best


def build(args, device, n_classes):
    from thunder.models.pretrained_models import get_model_from_name

    from src.models import ThunderBackboneAdapter
    from src.models.tile.supervised_oracles import OracleSpec, SupervisedOracleEncoder

    raw, transform, _ = get_model_from_name(args.model_name, str(device))
    raw = raw.to(device).eval()
    adapter = ThunderBackboneAdapter(raw, transform=transform)
    from src.models.online_tile_eaf import pooled_embedding

    with torch.no_grad(), _autocast(device, args.amp_dtype):
        size = adapter.input_size or 224
        out_dim = pooled_embedding(raw(torch.zeros(1, 3, size, size, device=device))).shape[-1]
    spec = OracleSpec(method=args.method, keep_rate=args.keep_rate,
                      locations=tuple(args.prune_locations) if args.prune_locations else None,
                      target_flops_ratio=args.target_flops_ratio, granularity=args.granularity,
                      use_lora=args.method not in ("diffrate", "dyt"), pruning_rate=args.pruning_rate,
                      llf=not args.no_llf, adapter_dim=args.adapter_dim)
    enc = SupervisedOracleEncoder(raw, adapter, spec, n_classes=n_classes, embed_out_dim=int(out_dim),
                                  lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                                  gradient_checkpointing=args.gradient_checkpointing).to(device)
    return enc, transform


def subset_loader(ds, n, batch_size, num_workers, seed):
    from torch.utils.data import DataLoader, Subset

    idx = np.arange(len(ds))
    if n and n < len(ds):
        idx = np.sort(np.random.default_rng(seed).choice(len(ds), n, replace=False))
    return DataLoader(Subset(ds, idx.tolist()), batch_size=batch_size, shuffle=False, num_workers=num_workers,
                      pin_memory=True)


@torch.no_grad()
def collect(fn, loader, device, amp):
    feats, labels = [], []
    for images, y in loader:
        with _autocast(device, amp):
            feats.append(fn(images.to(device, non_blocking=True)).float())
        labels.append(y.to(device))
    return torch.cat(feats), torch.cat(labels)


def evaluate_head(enc, loader, device, amp):
    enc.eval()
    logits, y = collect(lambda im: enc(im)["logits"], loader, device, amp)
    return balanced_accuracy(logits.argmax(1).cpu().numpy(), y.cpu().numpy())


def param_groups(enc, args):
    groups = {"lora": [], "predictor": [], "head": [], "arch": []}
    for name, p in enc.named_parameters():
        if not p.requires_grad:
            continue
        if "proxies" in name:
            groups["arch"].append(p)
        elif name.split(".")[0] in ("predictors", "cropr", "dispatchers", "adapters"):
            groups["predictor"].append(p)
        elif name.startswith("head"):
            groups["head"].append(p)
        elif "lora_" in name:
            groups["lora"].append(p)
        else:
            raise RuntimeError(f"unexpected trainable parameter {name}")
    lrs = {"lora": args.lr, "predictor": args.predictor_lr, "head": args.head_lr, "arch": args.arch_lr}
    wds = {"lora": args.weight_decay, "predictor": args.weight_decay, "head": args.weight_decay, "arch": 0.0}
    return [{"params": v, "lr": lrs[k], "base_lr": lrs[k], "weight_decay": wds[k], "name": k}
            for k, v in groups.items() if v]


def set_lr(opt, step, total, warmup, min_ratio):
    for g in opt.param_groups:
        if g["name"] == "arch":  # DiffRate: cosine arch_lr -> arch_min_lr, no warm-up
            lo = g["min_lr"]
            g["lr"] = lo + (g["base_lr"] - lo) * 0.5 * (1 + math.cos(math.pi * step / max(total, 1)))
            continue
        if step < warmup:
            g["lr"] = g["base_lr"] * (step + 1) / warmup
        else:
            frac = (step - warmup) / max(total - warmup, 1)
            g["lr"] = g["base_lr"] * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * frac)))


def export_embeddings(enc, loaders, ddir: Path, arm: str, device, amp, export_full: bool):
    enc.eval()
    for split, loader in loaders.items():
        buf = {arm: [], "full": []}
        labels = []
        with torch.no_grad():
            for images, y in loader:
                images = images.to(device, non_blocking=True)
                with _autocast(device, amp):
                    buf[arm].append(enc(images)["embedding"].float().cpu().numpy())
                    if export_full:
                        buf["full"].append(enc.teacher(images)["embedding"].float().cpu().numpy())
                labels.append(y.numpy())
        for name, chunks in buf.items():
            if chunks:
                (ddir / name).mkdir(parents=True, exist_ok=True)
                np.save(ddir / name / f"{split}.npy", np.concatenate(chunks).astype(np.float32))
        np.save(ddir / f"labels_{split}.npy", np.concatenate(labels).astype(np.int64))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment-id")
    p.add_argument("--variant-id")
    p.add_argument("--experiment-registry", type=Path, default=None)
    p.add_argument("--smoke", action="store_true", help="no registry; write only under --smoke-dir")
    p.add_argument("--smoke-dir", type=Path)
    p.add_argument("--base-data-folder", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--model-name", default="titan")
    p.add_argument("--method", required=True, choices=("dynamicvit", "evit_ft", "diffrate", "cropr", "dyt"))
    p.add_argument("--keep-rate", type=float, default=0.7)
    p.add_argument("--prune-locations", type=int, nargs="*", default=None)
    p.add_argument("--target-flops-ratio", type=float, default=0.687)
    p.add_argument("--granularity", type=int, default=16)
    p.add_argument("--pruning-rate", type=int, default=32, help="CroPR tokens pruned per block")
    p.add_argument("--no-llf", action="store_true", help="CroPR without last-layer fusion")
    p.add_argument("--adapter-dim", type=int, default=64, help="DyT adapter bottleneck")
    p.add_argument("--gmacs-images", type=int, default=256, help="DyT: val images averaged for the data-dependent GMACs")
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=None, help="default: 30 (DynamicViT/EViT fine-tuning), 3 (DiffRate)")
    p.add_argument("--max-train-images", type=int, default=250_000, help="cap on images seen (EAF-comparable budget)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4, help="LoRA lr (EAF distillation value)")
    p.add_argument("--predictor-lr", type=float, default=1e-3)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--arch-lr", type=float, default=0.01)
    p.add_argument("--arch-min-lr", type=float, default=0.001)
    p.add_argument("--diffrate-lambda", type=float, default=5.0)
    p.add_argument("--diffrate-warmup", action="store_true", help="DiffRate --warmup_compression_rate (lambda=0, epoch 0)")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--teacher-images", type=int, default=50_000)
    p.add_argument("--val-max-images", type=int, default=5_000)
    p.add_argument("--eval-every", type=int, default=1000, help="steps between val selections")
    p.add_argument("--max-steps", type=int, default=None, help="hard cap (smoke)")
    p.add_argument("--amp-dtype", choices=("bf16", "fp16"), default="bf16")
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--emb-out", type=Path, default=None, help="embedding export root (default: run derived cache)")
    p.add_argument("--no-export", action="store_true")
    p.add_argument("--no-export-full", action="store_true", help="reuse an existing Full export as --reference-emb-dir")
    args = p.parse_args()
    if args.epochs is None:
        args.epochs = {"diffrate": 3, "cropr": 50, "dyt": 100}.get(args.method, 30)
    args.tile_encoder = "conch_v15" if args.model_name == "titan" else args.model_name

    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "4")))  # shared CPU hosts
    from src.utils import set_seed

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        if args.smoke_dir is None:
            raise SystemExit("--smoke needs --smoke-dir")
        ckpt_dir = args.smoke_dir / "checkpoints" / args.dataset
        emb_root = args.emb_out or args.smoke_dir / "embeddings"
        result_dir = args.smoke_dir / "results" / args.dataset
        arm = f"smoke_{args.method}"
    else:
        from src.wsi_pipeline.experiment_registry import prepare_experiment_run

        if not (args.experiment_id and args.variant_id):
            raise SystemExit("--experiment-id/--variant-id are required (or --smoke)")
        run = prepare_experiment_run(args, family="tile_eaf", stage="supervised_oracle")
        ckpt_dir = run.checkpoint_dir / args.dataset
        emb_root = args.emb_out or run.derived_cache_dir / "thunder_embeddings"
        result_dir = run.result_dir / args.dataset
        arm = args.variant_id
    for d in (ckpt_dir, result_dir):
        d.mkdir(parents=True, exist_ok=True)

    # data ---------------------------------------------------------------------------
    from thunder.models.pretrained_models import get_model_from_name  # noqa: F401  (fail early)

    from omegaconf import OmegaConf
    import thunder

    cfg = OmegaConf.load(Path(thunder.__file__).parent / "config" / "dataset" / f"{args.dataset}.yaml")
    n_classes = int(cfg.nb_classes)
    enc, transform = build(args, device, n_classes)
    train_l, val_l, test_l, class_names, n_classes_l = build_thunder_loaders(
        args.dataset, args.base_data_folder, transform, batch_size=args.batch_size, num_workers=args.num_workers)
    assert n_classes_l == n_classes
    from torch.utils.data import DataLoader

    gen = torch.Generator().manual_seed(args.seed)
    train_ds = train_l.dataset
    shuffled = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=len(train_ds) > args.batch_size,
                          num_workers=args.num_workers, pin_memory=True, generator=gen, persistent_workers=args.num_workers > 0)
    val_sel = subset_loader(val_l.dataset, args.val_max_images, args.batch_size, args.num_workers, args.seed)
    log(f"{args.dataset}: n_classes={n_classes} train={len(train_ds)} val={len(val_l.dataset)} test={len(test_l.dataset)} "
        f"method={args.method} locations={enc.locations}")

    # 1. teacher head ------------------------------------------------------------------
    t0 = time.time()
    tr_sub = subset_loader(train_ds, args.teacher_images, args.batch_size, args.num_workers, args.seed + 1)
    xtr, ytr = collect(lambda im: enc.teacher(im)["embedding"], tr_sub, device, args.amp_dtype)
    xva, yva = collect(lambda im: enc.teacher(im)["embedding"], val_sel, device, args.amp_dtype)
    t_ba, t_wd, t_state = fit_linear_head(xtr, ytr, xva, yva, n_classes)
    enc.head.load_state_dict(t_state)
    teacher_head = copy.deepcopy(enc.head).requires_grad_(False).eval()
    teacher_seconds = time.time() - t0
    log(f"teacher head: val BA {t_ba:.4f} (wd {t_wd}) on {len(xtr)} train embeddings, {teacher_seconds:.0f}s")
    # class-balanced CE (THUNDER probes are class-balanced); frequencies from the teacher-head train subset
    counts = torch.bincount(ytr, minlength=n_classes).float().clamp_min(1)
    class_weight = (counts.sum() / (n_classes * counts)).to(device)
    del xtr, ytr, xva, yva

    # 2. training ------------------------------------------------------------------------
    steps_per_epoch = len(shuffled)
    total = min(args.epochs * steps_per_epoch, max(1, args.max_train_images // args.batch_size))
    if args.max_steps:
        total = min(total, args.max_steps)
    warmup = int(args.warmup_frac * total) if args.method != "diffrate" else 0
    opt = torch.optim.AdamW(param_groups(enc, args))
    for g in opt.param_groups:
        g["min_lr"] = args.arch_min_lr
    log(f"training {total} steps (bs {args.batch_size}, {steps_per_epoch} steps/epoch), "
        f"{sum(p.numel() for g in opt.param_groups for p in g['params'])} trainable params")
    best = {"val_ba": -1.0, "step": -1, "state": None}
    history = []
    step = 0
    t_train = time.time()
    peak = 0.0

    def select(step):
        val_ba = evaluate_head(enc, val_sel, device, args.amp_dtype)
        rec = {"step": step, "val_ba": val_ba}
        ok = True
        if args.method == "diffrate":
            with torch.no_grad():
                g = float(enc._analytic_gmacs([v for pair in zip(*enc.diffrate_kept()) for v in pair]))
            rec["analytic_gmacs"], rec["target_gmacs"] = g, float(enc.target_gmacs)
            ok = g <= 1.02 * enc.target_gmacs
        history.append(rec)
        log(f"select step {step}: {rec}")
        if ok and val_ba > best["val_ba"]:
            best.update(val_ba=val_ba, step=step, state=enc.trainable_state_dict())
        enc.train()

    from src.models.tile.supervised_oracles import DIFFRATE_VITL_FULL_GMACS

    unit_scale = DIFFRATE_VITL_FULL_GMACS / enc.analytic_full_gmacs() if args.method == "diffrate" else 1.0
    step_seconds = 0.0
    enc.train()
    while step < total:
        for images, y in shuffled:
            if step >= total:
                break
            images, y = images.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_step = time.time()
            set_lr(opt, step, total, warmup, 0.01)
            if args.method == "evit_ft":
                from src.models.tile.supervised_oracles import evit_keep_rate

                enc.keep_rate_now = evit_keep_rate(step, total, args.keep_rate)
            with _autocast(device, args.amp_dtype):
                out = enc(images)
                if args.method == "dynamicvit":
                    from src.models.tile.supervised_oracles import dynamicvit_loss

                    t = enc.teacher(images)
                    loss, parts = dynamicvit_loss(out["logits"], y, teacher_head(t["embedding"]), out["tokens"],
                                                  t["tokens"], out["mask"], out["decisions"], enc.keep_ratios,
                                                  class_weight=class_weight)
                elif args.method == "cropr":
                    from src.models.tile.supervised_oracles import cropr_loss

                    loss, parts = cropr_loss(out["logits"], out["aux_logits"], y, class_weight=class_weight)
                elif args.method == "dyt":
                    from src.models.tile.supervised_oracles import dyt_loss

                    enc.complete_model = True
                    complete = enc(images)["logits"]
                    enc.complete_model = False
                    loss, parts = dyt_loss(out["logits"], complete, y, out["token_select"], target=args.keep_rate,
                                           class_weight=class_weight)
                elif args.method == "evit_ft":
                    loss = F.cross_entropy(out["logits"].float(), y, weight=class_weight)
                    parts = {"cls": loss.detach(), "keep_rate": torch.tensor(enc.keep_rate_now)}
                else:
                    from src.models.tile.supervised_oracles import diffrate_loss

                    lamb = 0.0 if (args.diffrate_warmup and step < steps_per_epoch) else args.diffrate_lambda
                    loss, parts = diffrate_loss(out["logits"], y, out["gmacs"], enc.target_gmacs, lamb=lamb,
                                                class_weight=class_weight, unit_scale=unit_scale)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 5.0)
            opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            if step >= 3:  # skip warm-up / cudnn autotune steps
                step_seconds += time.time() - t_step
            if device.type == "cuda":
                peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
            if step % 50 == 0:
                rate = max(step - 3, 0) * args.batch_size / max(step_seconds, 1e-6)
                log(f"step {step}/{total} loss {loss.item():.4f} " +
                    " ".join(f"{k}={float(v):.4g}" for k, v in parts.items()) + f" | {rate:.1f} img/s peak {peak:.1f} GiB")
            step += 1
            if step % args.eval_every == 0 or step == total:
                select(step)
    train_seconds = time.time() - t_train
    if best["state"] is None:  # DiffRate never inside the FLOP tolerance: keep the last state, flagged
        best.update(state=enc.trainable_state_dict(), step=step, val_ba=history[-1]["val_ba"] if history else -1,
                    flag="no state within 2% of the FLOP target; last state kept")
    enc.load_trainable_state_dict(best["state"])
    enc.eval()

    # 3. compute + checkpoint ------------------------------------------------------------
    from src.models.tile.supervised_oracles import analytic_gmacs, measure_gmacs, observed_tokens, realised_tokens

    size = enc.adapter.input_size or 224
    try:
        gm = measure_gmacs(enc, size, device, trunk=enc.trunk)
        gm_full = measure_gmacs(_FullOnly(enc), size, device, trunk=enc.trunk)
    except Exception as exc:  # pragma: no cover
        gm, gm_full = {"gmacs": None, "gmacs_source": f"fvcore failed: {exc}"[:200]}, {"gmacs": None}
    if args.method == "dyt":  # data-dependent MLP dispatch: average the observed schedule over real val tiles
        acc, n_img, probe = None, 0, None
        for images, _ in val_sel:
            for im in images:
                with _autocast(device, args.amp_dtype):
                    sch = np.asarray(observed_tokens(enc, im[None].to(device)), dtype=np.float64)
                acc = sch if acc is None else acc + sch
                probe = im[None] if probe is None else probe
                n_img += 1
                if n_img >= args.gmacs_images:
                    break
            if n_img >= args.gmacs_images:
                break
        schedule = [tuple(float(v) for v in row) for row in acc / n_img]
    else:
        with _autocast(device, args.amp_dtype):
            schedule = observed_tokens(enc, torch.zeros(1, 3, size, size, device=device))
    gm.update(analytic_gmacs(enc, schedule))
    if args.method == "dyt":  # fvcore saw one random tile; the data-dependent val average is the reported figure
        gm["gmacs_fvcore_random_tile"], gm["gmacs"] = gm.get("gmacs"), gm["gmacs_analytic"]
        gm["gmacs_source"] = f"analytic, mean over {args.gmacs_images} val tiles (data-dependent MLP dispatch)"
    tokens = realised_tokens(enc)
    meta = {
        "method": f"supervised_oracle:{args.method}", "supervised": True, "keep_rate": args.keep_rate,
        "locations": list(enc.locations), "n_patches": enc.n_patches, "prefix_tokens": enc.prefix,
        "patch_tokens_per_block": tokens, "tokens_attn_mlp_per_block": schedule, "mean_patch_tokens": float(np.mean(tokens)), **gm,
        "full_gmacs_fvcore": gm_full.get("gmacs"),
    }
    if args.method == "diffrate":
        pk, mk = enc.diffrate_kept()
        meta.update(target_flops_ratio=args.target_flops_ratio, target_gmacs_analytic=float(enc.target_gmacs),
                    prune_kept=pk, merge_kept=mk)
    if args.method == "dynamicvit":
        meta["keep_ratios"] = list(enc.keep_ratios)
    payload = {"config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
               "trainable_state_dict": best["state"], "teacher_head": teacher_head.state_dict(),
               "selection": {k: v for k, v in best.items() if k != "state"}, "history": history, "arm_meta": meta,
               "label_use": "SUPERVISED ORACLE: trained on THUNDER train labels of this dataset; selected on val"}
    tmp = ckpt_dir / "best.pt.tmp"
    torch.save(payload, tmp)
    tmp.replace(ckpt_dir / "best.pt")
    test_ba = evaluate_head(enc, DataLoader(test_l.dataset, batch_size=args.batch_size, num_workers=args.num_workers),
                            device, args.amp_dtype) if not args.no_export else None
    summary = {"dataset": args.dataset, "arm": arm, "teacher_head_val_ba": t_ba, "teacher_seconds": teacher_seconds,
               "train_steps": step, "train_images": step * args.batch_size, "train_seconds": train_seconds,
               "train_img_per_s_incl_eval": step * args.batch_size / max(train_seconds, 1e-6),
               "train_img_per_s_steps_only": max(step - 3, 0) * args.batch_size / max(step_seconds, 1e-6),
               "peak_gib": peak,
               "selected": {k: v for k, v in best.items() if k != "state"}, "own_head_test_ba": test_ba,
               "arm_meta": meta, "host_note": "timings are indicative only"}
    (result_dir / "oracle_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    log(f"summary: {json.dumps(summary, default=str)[:1500]}")

    # 4. export ---------------------------------------------------------------------------
    if not args.no_export:
        ddir = emb_root / args.dataset
        ddir.mkdir(parents=True, exist_ok=True)
        export_embeddings(enc, {"train": train_l, "val": val_l, "test": test_l}, ddir, arm, device, args.amp_dtype,
                          not args.no_export_full)
        (ddir / "meta.json").write_text(json.dumps({
            "dataset": args.dataset, "n_classes": n_classes, "class_names": list(class_names),
            "counts": {"train": len(train_ds), "val": len(val_l.dataset), "test": len(test_l.dataset)},
            "mean_patch_tokens": {arm: meta["mean_patch_tokens"], "full": float(enc.n_patches)},
            "gmacs_per_tile": {arm: meta.get("gmacs"), "full": meta.get("full_gmacs_fvcore")},
        }, indent=2) + "\n")
        arms_path = emb_root / "arms.json"
        arms = json.loads(arms_path.read_text()) if arms_path.exists() else {"arms": {}, "info": {}}
        entry = arms["arms"].get(arm, {})
        per = dict(entry.get("gmacs_per_dataset", {}))
        per[args.dataset] = meta.get("gmacs")
        vals = [v for v in per.values() if v is not None]
        arms["arms"][arm] = {**meta, "gmacs_per_dataset": per, "gmacs": float(np.mean(vals)) if vals else None}
        arms["arms"]["full"] = {"method": "full", "keep_ratio": 1.0, "n_patches": enc.n_patches,
                                "gmacs": meta.get("full_gmacs_fvcore"), "gmacs_source": "fvcore+sdpa_handle"}
        arms["info"] = {"model_name": args.model_name, "supervised_oracle": True,
                        "note": "oracle arm trained on this dataset's THUNDER train labels"}
        tmp = emb_root / f".arms.json.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(arms, indent=2, default=str) + "\n")
        tmp.replace(arms_path)
        (ddir / "argv.json").write_text(json.dumps(sys.argv) + "\n")
        (ddir / "DONE").write_text("ok\n")
        log(f"exported -> {ddir}")
    return 0


class _FullOnly(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = enc

    def forward(self, x):
        return self.enc.teacher(x)["embedding"]


if __name__ == "__main__":
    raise SystemExit(main())
