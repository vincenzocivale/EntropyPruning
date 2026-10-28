#!/usr/bin/env python
"""Tumour-region retention of tile selectors on annotated CAMELYON slides (paper Fig. 7). CPU only.

For each annotated tumour slide (C16 minus the 20 non-exhaustive slides, reported separately; C17 50 annotated), the
annotated tumour area per tile is computed from the ASAP polygons (tumour minus exclusion) on the Full CONCH tile grid
(level-0 coords, footprint = per-slide lattice step), then for each selector:
  wsi_eaf      tiles kept by WSI-EAF src01_keep15 (caches/wsi_eaf/<key>/src01_keep15__selection/*.npz, kept_idx)
  bl__*        auxiliary/selected_idx of wsi_baselines_v1 exports (EAGLE CHIEF top-k zoomed to 20x tiles; random_k ...)
fraction of tumour tiles / tumour area retained, kept budget, enrichment over random (= retention / budget).
Stratified by lesion class (C16 macro/micro, C17 macro/micro/itc).

  python scripts/analysis/camelyon_tumour_retention.py --variant-id tumour_retention
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.wsi_pipeline import camelyon as cam  # noqa: E402

DEFAULT_SELECTORS = ("wsi_eaf", "bl__eagle__k25__tile_wsi__titan", "bl__eagle__k100__tile_wsi__titan",
                     "bl__eagle__k400__tile_wsi__titan", "bl__random_k__r0.15_s0__none__titan",
                     "bl__random_k__r0.15_s0__tile_wsi__titan")


def kept_indices(root: Path, key: str, selector: str, sid: str):
    if selector == "wsi_eaf":
        p = root / "caches/wsi_eaf" / key / "src01_keep15__selection" / f"{sid}.npz"
        return np.load(p)["kept_idx"] if p.exists() else None
    p = root / "caches/wsi_eaf" / key / selector / f"{sid}.npyd" / "auxiliary" / "selected_idx.npy"
    return np.load(p) if p.exists() else None


def analyse(root: Path, key: str, selectors, raw: Path, labels: pd.DataFrame) -> list[dict]:
    from src.wsi_pipeline.numpy_store import preferred_path, read_array
    from src.wsi_pipeline.patch_geometry import titan_patch_size_lv0

    rows = []
    for r in labels[labels.has_annotation.astype(bool)].itertuples():
        src = preferred_path(root / "caches/tile_eaf" / key / "conch_v15" / f"{r.slide_id}.npyd")
        if not src.exists():
            continue
        coords = np.asarray(read_array(src, "coords"))[:, :2]
        step = titan_patch_size_lv0(coords)
        geom = cam.tumour_geometry(cam.parse_asap_xml(raw / "annotations" / f"{r.slide_id}.xml"))
        area = cam.tile_tumour_area(coords, step, geom)
        for sel in selectors:
            idx = kept_indices(root, key, sel, r.slide_id)
            if idx is None:
                continue
            for thr in (0.0, 0.5):
                st = cam.retention_stats(area, idx, step, min_frac=thr)
                rows.append({"cache_key": key, "slide_id": r.slide_id, "lesion": r.lesion, "selector": sel,
                             "tumour_tile_min_frac": thr, "lattice_step": step,
                             "c16_non_exhaustive": r.slide_id in cam.C16_NON_EXHAUSTIVE, **st})
    return rows


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    d = df[~df.c16_non_exhaustive & (df.n_tumour_tiles > 0)]
    out = []
    for (key, sel, thr), g in d.groupby(["cache_key", "selector", "tumour_tile_min_frac"]):
        for lesion, h in [("all", g)] + list(g.groupby("lesion")):
            rng = np.random.default_rng(42)
            boot = [h.tumour_tile_enrichment.to_numpy()[rng.integers(0, len(h), len(h))].mean() for _ in range(2000)]
            out.append({"cache_key": key, "selector": sel, "tumour_tile_min_frac": thr, "lesion": lesion, "n_slides": len(h),
                        "budget_mean": h.budget.mean(), "tile_retention_mean": h.tumour_tile_retention.mean(),
                        "area_retention_mean": h.tumour_area_retention.mean(),
                        "tile_enrichment_mean": h.tumour_tile_enrichment.mean(),
                        "tile_enrichment_ci_low": np.percentile(boot, 2.5), "tile_enrichment_ci_high": np.percentile(boot, 97.5),
                        "frac_slides_any_tumour_kept": h.any_tumour_tile_kept.astype(float).mean()})
    return pd.DataFrame(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant-id", default="tumour_retention")
    ap.add_argument("--experiment-id", default="wsi_eval_camelyon_conch15_titan")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-root", type=Path, default=Path(os.environ.get("EAF_WSI_ROOT", "")))
    ap.add_argument("--keys", nargs="+", default=("camelyon16_v1", "camelyon17_v1"))
    ap.add_argument("--selectors", nargs="+", default=DEFAULT_SELECTORS)
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.out_dir is None:
        from src.wsi_pipeline.experiment_registry import prepare_experiment_run

        out = prepare_experiment_run(a, family="wsi_eaf", stage="evaluation").result_dir
    else:
        out = a.out_dir
        out.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in a.keys:
        lab_p = a.data_root / "manifests" / key / "labels.csv"
        if not lab_p.exists():
            continue
        raw = a.data_root / "datasets/downstream/wsi_level" / key / "raw"
        rows += analyse(a.data_root, key, a.selectors, raw, pd.read_csv(lab_p))
    df = pd.DataFrame(rows)
    df.to_csv(out / "retention_per_slide.csv", index=False)
    s = summarise(df) if len(df) else pd.DataFrame()
    s.to_csv(out / "retention_summary.csv", index=False)
    (out / "retention_provenance.json").write_text(json.dumps({"keys": list(a.keys), "selectors": list(a.selectors),
        "n_rows": len(df), "excluded_c16_non_exhaustive": sorted(cam.C16_NON_EXHAUSTIVE)}, indent=2))
    print(s.to_string(index=False) if len(s) else "no selections available yet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
