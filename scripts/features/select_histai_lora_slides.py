#!/usr/bin/env python
"""CPU only: ~1,000 HISTAI training slides for the PRISM2 LoRA distillation (label-free), proportional over the 7 subsets.

Training slides = the 'train' split of the WSI-EAF forecaster/student (assign_case_splits: case-disjoint per subset,
seed 17, 0.70/0.15/0.15, case_id as in build_manifest) -> the validation and test slides of WSI-EAF are never used.
Writes slide_id,subset,raw_path,coords_path (default: $EAF_WSI_ROOT/scratch/prism2_lora/histai_lora_slides.csv).

    python scripts/features/select_histai_lora_slides.py [--n 1000] [--seed 42] [--out <csv>]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.wsi.wsi_forecaster_dataset import assign_splits  # noqa: E402

MANIFEST = "datasets/pretraining/histai_eaf_wsi_v1/manifests/conch_v15_complete_v1/slides.csv"


def select(manifest: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    t = manifest[["slide_id", "subset", "raw_path", "coords_path"]].assign(project=manifest["subset"])
    t["case_id"] = t.slide_id.str.extract(r"^(.*__case_[^_]+)__", expand=False).fillna(t.slide_id)
    train = assign_splits(t)
    train = train[train.split == "train"].sort_values("slide_id")
    share = n * train.subset.value_counts() / len(train)
    quota = share.astype(int)
    quota[(share - quota).sort_values(ascending=False).index[: n - int(quota.sum())]] += 1  # largest remainder
    rng = np.random.default_rng(seed)
    parts = [g.iloc[np.sort(rng.choice(len(g), quota[s], replace=False))] for s, g in train.groupby("subset")]
    return pd.concat(parts).sort_values("slide_id")[["slide_id", "subset", "raw_path", "coords_path"]].reset_index(drop=True)


def main() -> None:
    root = Path(os.environ.get("EAF_WSI_ROOT", ""))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=root / "scratch/prism2_lora/histai_lora_slides.csv")
    args = ap.parse_args()
    sel = select(pd.read_csv(root / MANIFEST), args.n, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sel.to_csv(args.out, index=False)
    print(f"{len(sel)} slides -> {args.out}\n{sel.subset.value_counts().to_string()}")


if __name__ == "__main__":
    main()
