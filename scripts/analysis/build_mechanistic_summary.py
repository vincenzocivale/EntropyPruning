#!/usr/bin/env python
"""CPU-only mechanistic summary of Full vs EAF (keep15): six-task relation table, dataset-level geometry, exploratory
correlations (n=6, no inference), tile-count sensitivity, figures, RUN_COMPLETE.json. Reads existing results only
(sha256 verified before/after); writes a NEW dir $EAF_WSI_ROOT/results/analysis/mechanistic_summary/<UTC-ts>/.
Aborted (20260930T091415Z) and superseded (20260930T091644Z) sibling dirs are never read.
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[2])); from src.wsi_pipeline.cpu_only import enforce_cpu_only; enforce_cpu_only()  # noqa: E401,E702,E402

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

from src.wsi_pipeline import mechanistic_summary as ms  # noqa: E402

PANEL = "results/wsi_evaluation/pathobench_panel/pathobench_panel_v1/20260930T082408Z__full_vs_eaf_keep15"
DEFAULTS = {
    "geometry_dir": "results/analysis/representation_geometry/20260930T091329Z",
    "prediction_dir": "results/analysis/prediction_preservation/20260930T091445Z",
    "task_geometry_dir": "results/analysis/task_geometry/20260930T091736Z",
    "panel_run": PANEL,
    "hardening_dir": PANEL + "__hardening_v1",
}


def main(argv=None) -> int:
    root = Path(os.environ["EAF_WSI_ROOT"]) if os.environ.get("EAF_WSI_ROOT") else None
    ap = argparse.ArgumentParser()
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), default=str(root / v) if root else None)
    ap.add_argument("--out-base", default=str(root / "results/analysis/mechanistic_summary") if root else None)
    ap.add_argument("--n-boot", type=int, default=ms.N_BOOT)
    ap.add_argument("--seed", type=int, default=ms.SEED)
    ap.add_argument("--skip-tile-sensitivity", action="store_true")
    a = ap.parse_args(argv)
    dirs = {k: getattr(a, k) for k in DEFAULTS}
    files = ms.resolve_sources(**dirs)
    before = ms.hash_files(files)
    out = Path(a.out_base) / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=False)
    try:
        tables = ms.load_tables(files)
        tile = None if a.skip_tile_sensitivity else ms.write_tile_sensitivity(tables, out, a.n_boot, a.seed)
        if tile is not None:
            for (ds, sc), df in tile["frames"].items():
                if sc == "dataset_geometry":
                    print(ds, "n_tiles quartile edges (q25, q50, q75):", ms.quartile_edges(df["n_tiles"]))
        ms.build_summary(tables, out, before, dirs, tile, a.n_boot, a.seed)
        after = ms.hash_files(files)
        ok = ms.sources_unchanged(before, after)
        (out / "RUN_COMPLETE.json").write_text(json.dumps({
            "status": "complete" if ok else "sources_modified", "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "cpu_only": True, "gpu_used": False, "sources_unchanged": ok, "n_tasks": ms.N_TASKS,
            "causal_claims_made": False, "exploratory_correlations_flagged": True}, indent=2))
        print(out)
        return 0 if ok else 1
    except Exception as e:  # noqa: BLE001
        (out / "RUN_ABORTED.json").write_text(json.dumps({"status": "aborted", "error": repr(e), "traceback": traceback.format_exc()}, indent=2))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
