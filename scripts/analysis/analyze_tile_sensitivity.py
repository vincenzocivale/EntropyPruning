#!/usr/bin/env python
"""CPU-only tile-count sensitivity of the Full-vs-EAF geometry and score shifts, per dataset (never pooled).

n_tiles comes from the existing per_slide_global.csv / per_slide_knn.csv (no extraction); n_tiles = -1 (unknown) is excluded.
Writes tile_sensitivity.csv, tile_sensitivity_bins.csv, tile_sensitivity_small_vs_rest.csv, figures/tile_sensitivity.{pdf,png}
into a NEW dir $EAF_WSI_ROOT/results/analysis/mechanistic_summary/<UTC-ts>/ (exist_ok=False). Exploratory: n_tiles is
confounded with slide size, tissue amount and label.
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2])); from src.wsi_pipeline.cpu_only import enforce_cpu_only; enforce_cpu_only()  # noqa: E401,E702,E402

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

from src.wsi_pipeline import mechanistic_summary as ms  # noqa: E402

DEFAULT_GEOMETRY = "results/analysis/representation_geometry/20260930T091329Z"
DEFAULT_PREDICTION = "results/analysis/prediction_preservation/20260930T091445Z"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    root = Path(os.environ["EAF_WSI_ROOT"]) if os.environ.get("EAF_WSI_ROOT") else None
    ap.add_argument("--geometry-dir", default=str(root / DEFAULT_GEOMETRY) if root else None)
    ap.add_argument("--prediction-dir", default=str(root / DEFAULT_PREDICTION) if root else None)
    ap.add_argument("--out-base", default=str(root / "results/analysis/mechanistic_summary") if root else None)
    ap.add_argument("--n-boot", type=int, default=ms.N_BOOT)
    ap.add_argument("--seed", type=int, default=ms.SEED)
    a = ap.parse_args(argv)
    import pandas as pd
    g, p = Path(a.geometry_dir), Path(a.prediction_dir)
    for d in (g, p):
        ms.assert_not_ignored(d)
    files = {"g": g / "per_slide_global.csv", "k": g / "per_slide_knn.csv", "s": p / "per_case_shifts.csv"}
    before = ms.hash_files(files)
    tables = {"per_slide_global": pd.read_csv(files["g"]), "per_slide_knn": pd.read_csv(files["k"]), "shifts": pd.read_csv(files["s"])}
    out = Path(a.out_base) / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=False)
    try:
        res = ms.write_tile_sensitivity(tables, out, a.n_boot, a.seed)
        for (ds, sc), df in res["frames"].items():
            if sc == "dataset_geometry":
                print(ds, "n_tiles quartile edges (q25, q50, q75):", ms.quartile_edges(df["n_tiles"]))
        ok = ms.sources_unchanged(before, ms.hash_files(files))
        (out / "RUN_COMPLETE.json").write_text(json.dumps({
            "status": "complete", "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "cpu_only": True, "gpu_used": False, "sources_unchanged": ok, "part": "tile_sensitivity_only"}, indent=2))
        print(out)
        return 0 if ok else 1
    except Exception as e:  # noqa: BLE001
        (out / "RUN_ABORTED.json").write_text(json.dumps({"status": "aborted", "error": repr(e)}, indent=2))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
