#!/usr/bin/env python
"""LoRA distillation of PRISM2 (label-free): Tile-EAF Virchow2 tiles -> Full PRISM2 base embedding of the same slide.

Student = Prism2SlideEncoder + LoRA (r8, alpha 32, dropout 0.05) on the attention projections (src/models/wsi/prism2_lora.py);
input = Tile-EAF CLS tiles (caches/tile_eaf/<key>/virchow2__pruned_src02_keep15@224px_0.5mpp); target = frozen PRISM2
`get_base_embedding` of the Full tiles of the same slide, computed once and stored (<out-dir>/targets.npz, reused).
Loss = 1 - cosine(student, target). The WSI-EAF student (distill_wsi_titan.py) adds MSE on unit vectors and a pairwise
term, but it trains with batch 1, where the pairwise term is identically 0 and the MSE equals 2(1-cos)/D: kept out here.
Same optimiser recipe as that student: AdamW lr 1e-4 wd 1e-4, cosine annealing over --epochs, grad clip 1.0, 16 slides
per optimiser step (one slide per forward, no padding), early stopping on val loss (patience 6), seed 42.
Validation = 15% of the selected slides, case-disjoint (seed 42). Epoch 0 = frozen PRISM2 on Tile-EAF tiles (LoRA B=0).

    python scripts/training/distill_prism2_lora.py --cache-key prism2_histai_lora --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.wsi.prism2_encoder import PRISM2_REVISION, load_prism2_slide_encoder  # noqa: E402
from src.models.wsi.prism2_lora import apply_lora, embed, lora_state_dict  # noqa: E402
from src.wsi_pipeline import prism2_cache as pc  # noqa: E402
from src.wsi_pipeline.numpy_store import read_array  # noqa: E402


def split_slides(ids: list[str], val_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    """Case-disjoint split (HISTAI case = `<subset>__case_N`; other ids are their own case); at least one val case."""
    case = lambda s: s.split("__slide_")[0]  # noqa: E731
    cases = sorted({case(s) for s in ids})
    random.Random(seed).shuffle(cases)
    val_cases, n = set(), 0
    for c in cases:
        if n >= val_fraction * len(ids) and val_cases:
            break
        val_cases.add(c)
        n = sum(case(s) in val_cases for s in ids)
    if len(val_cases) == len(cases):
        raise SystemExit("not enough slides for a train/val split")
    return [s for s in ids if case(s) not in val_cases], [s for s in ids if case(s) in val_cases]


class Tiles(torch.utils.data.Dataset):
    def __init__(self, dirs: list[Path], ids: list[str]):
        self.dirs, self.ids = dirs, ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return i, *(torch.from_numpy(np.asarray(read_array(d / f"{self.ids[i]}.npyd", "tile_embeddings"))) for d in self.dirs)


def loader(ds, shuffle, workers, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(ds, batch_size=None, shuffle=shuffle, num_workers=workers, generator=g, prefetch_factor=2 if workers else None)


def make_targets(enc, base: Path, ids: list[str], path: Path, device, workers: int) -> np.ndarray:
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if list(z["ids"]) == ids:
            return z["emb"]
        raise SystemExit(f"{path} exists for a different slide set; use another --out-dir or delete it")
    out, t0 = np.zeros((len(ids), 2560), np.float32), time.time()
    for k, (i, full) in enumerate(loader(Tiles([base / pc.FULL_DIR], ids), False, workers)):
        with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out[i] = enc.get_base_embedding(full.float().to(device)[None]).float().cpu().numpy()[0]
        if (k + 1) % 50 == 0 or k + 1 == len(ids):
            print(f"targets step {k + 1}/{len(ids)} ({time.time() - t0:.0f}s)", flush=True)
    np.savez(path, ids=np.array(ids), emb=out)
    return out


def run_epoch(enc, dl, targets, device, train, opt=None, slides_per_step=16):
    enc.train(train)
    cos, n_steps = [], len(dl)
    if train:
        opt.zero_grad(set_to_none=True)
    for k, (i, eaf) in enumerate(dl):
        tgt = targets[i].to(device)
        with torch.set_grad_enabled(train), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            c = F.cosine_similarity(embed(enc, eaf.float().to(device)[None]).float()[0], tgt, dim=0)
        cos.append(float(c))
        if train:
            ((1 - c) / slides_per_step).backward()
            if (k + 1) % slides_per_step == 0 or k + 1 == n_steps:
                torch.nn.utils.clip_grad_norm_([p for p in enc.parameters() if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if (k + 1) % 100 == 0:
                print(f"  step {k + 1}/{n_steps} train_cos={np.mean(cos):.4f}", flush=True)
    return float(np.mean(cos))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(os.environ.get("EAF_WSI_ROOT", ""))
    ap.add_argument("--cache-key", required=True)
    ap.add_argument("--data-root", type=Path, default=root)
    ap.add_argument("--slides", type=Path, default=root / "scratch/prism2_lora/histai_lora_slides.csv", help="csv with a slide_id column")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--slides-per-step", type=int, default=16)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-slides", type=int, default=0, help="debug: first N slides of the csv")
    args = ap.parse_args(argv)

    base = args.data_root / "caches/tile_eaf" / args.cache_key
    want = pd.read_csv(args.slides).slide_id.tolist()
    have = {p.name.removesuffix(".npyd") for d in (pc.FULL_DIR, pc.EAF_DIR) for p in (base / d).glob("*.npyd")}
    ids = [s for s in want if s in have][: args.max_slides or None]
    ids = [s for s in ids if all((base / d / f"{s}.npyd").exists() for d in (pc.FULL_DIR, pc.EAF_DIR))]
    print(f"slides: {len(ids)}/{len(want)} of the list have both caches")
    if not ids:
        raise SystemExit("no slide of --slides has both caches")
    train_ids, val_ids = split_slides(ids, args.val_fraction, args.seed)
    print(f"train {len(train_ids)} / val {len(val_ids)} slides", flush=True)
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        from src.wsi_pipeline.gpu_lock import guard_current_process_for_cuda

        print("gpu guard:", guard_current_process_for_cuda(), flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    enc = load_prism2_slide_encoder(args.snapshot, device=device)
    tgt_all = torch.from_numpy(make_targets(enc, base, ids, args.out_dir / "targets.npz", device, args.num_workers))
    pos = {s: i for i, s in enumerate(ids)}
    # targets are indexed by the dataset position, so give each split its own target rows
    tg_train, tg_val = (tgt_all[[pos[s] for s in part]] for part in (train_ids, val_ids))
    apply_lora(enc, args.lora_r, args.lora_alpha, args.lora_dropout, args.seed).to(device)
    params = [p for p in enc.parameters() if p.requires_grad]
    print(f"trainable LoRA parameters: {sum(p.numel() for p in params):,}", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    d_eaf = [base / pc.EAF_DIR]
    train_dl = loader(Tiles(d_eaf, train_ids), True, args.num_workers, args.seed)
    val_dl = loader(Tiles(d_eaf, val_ids), False, args.num_workers)

    log = [{"epoch": 0, "val_cosine": run_epoch(enc, val_dl, tg_val, device, False)}]
    log[0]["val_loss"] = 1 - log[0]["val_cosine"]
    print(f"epoch 0/{args.epochs} val_cosine={log[0]['val_cosine']:.4f} (frozen PRISM2, Tile-EAF tiles vs Full target)", flush=True)
    best, bad = log[0]["val_loss"], 0
    for ep in range(1, args.epochs + 1):
        tr = run_epoch(enc, train_dl, tg_train, device, True, opt, args.slides_per_step)
        va = run_epoch(enc, val_dl, tg_val, device, False)
        sched.step()
        log.append({"epoch": ep, "train_cosine": tr, "val_cosine": va, "val_loss": 1 - va})
        print(f"epoch {ep}/{args.epochs} train_cosine={tr:.4f} val_cosine={va:.4f} val_loss={1 - va:.5f} lr={sched.get_last_lr()[0]:.2e}", flush=True)
        if 1 - va < best - 1e-6:
            best, bad = 1 - va, 0
            torch.save({"lora": lora_state_dict(enc), "args": {k: str(v) for k, v in vars(args).items()}, "epoch": ep,
                        "val_loss": best, "prism2_revision": PRISM2_REVISION}, args.out_dir / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop: {bad} epochs without improvement", flush=True)
                break
    (args.out_dir / "log.json").write_text(json.dumps({"val_cosine_frozen": log[0]["val_cosine"], "best_val_loss": best,
                                                      "train": train_ids, "val": val_ids, "epochs": log}, indent=1))
    print(f"frozen val_cosine {log[0]['val_cosine']:.4f} -> best LoRA val_cosine {1 - best:.4f}; checkpoint {args.out_dir / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
