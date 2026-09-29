#!/usr/bin/env python
"""Run the frozen ``hest_spatial_v1`` protocol (Full CONCH v1.5 vs Tile-EAF src02_keep15, tile level).

    python scripts/evaluation/evaluate_hest_spatial.py [--dry-run] [--cohorts breast kidney]
        [--analyses primary_test_split secondary_patient_cv] [--programs ...] [--n-bootstrap 2000]
        [--out-root DIR] [--config configs/evaluation/hest_spatial_v1.toml]

Output run directory: <out-root>/<UTC-ts>__full_vs_eaf_keep15 (created with exist_ok=False).
RUN_COMPLETE.json is written LAST and only on success; any exception writes RUN_ABORTED.json and
re-raises. ``--dry-run`` writes nothing: it prints split sizes, program coverage / eligibility and a
memory plan (informativeness and every model fit are NOT computed).
"""
from __future__ import annotations

import argparse
import resource
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline import hest_spatial_protocol as hp  # noqa: E402
from src.wsi_pipeline.tcga_run_registry import COMPLETE_NAME, mark_aborted  # noqa: E402


def _rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6   # Linux: kB


def format_plan(plan: dict, cfg: dict, timings: dict, out_dir: Path) -> str:
    L = [f"hest_spatial_v1 DRY RUN (nothing written); would write {out_dir}",
         f"config {cfg['_path']}  sha256={cfg['_sha256'][:12]}",
         "level=tile only (wsi_spot_resolved: not_defined); informativeness NOT computed in dry-run"]
    for key, c in plan["cohorts"].items():
        L.append(f"\n== cohort {key} ({c['role']}) ==")
        for s in ("train", "validation", "test", "ALL"):
            d = c["splits"][s]
            L.append(f"  {s:<11} patients={d['n_patients']:>3} slides={d['n_slides']:>4} spots={d['n_spots']:>7}")
        for name, a in c["analyses"].items():
            L.append(f"  analysis {name}: {a}")
        L.append("  program coverage (train-only stats) / eligibility (>= "
                 f"{cfg['programs']['min_signature_coverage']}):")
        for p, s in c["programs"].items():
            L.append(f"    {p:<18} declared={s['n_declared']} present={s['n_present']} usable={s['n_usable']} "
                     f"coverage={s['coverage']:.3f} -> {'ELIGIBLE' if s['included'] else 'EXCLUDED'}"
                     f"{'' if not s['constant_in_train'] else ' constant_in_train=' + ','.join(s['constant_in_train'])}")
    L.append("\ntimings (s): " + ", ".join(f"{k}={v:.1f}" for k, v in timings.items()))
    L.append(f"peak RSS so far: {_rss_gb():.2f} GB")
    L.append("memory plan: expression is STREAMED (deflate member of the 27 GB npz, 1024-row chunks ~0.24 GB, only the "
             "program-gene columns kept, ~0.1 GB); Full+EAF embeddings float32 2 x 0.36 GB; ridge fits copy the train "
             "block as float64 (<= n_train x 768 x 8 B, ~0.3 GB) a few times; predictions long CSV ~0.6M rows.")
    return "\n".join(L)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=hp.DEFAULT_CONFIG)
    ap.add_argument("--cohorts", nargs="+", help="subset of the config cohorts (default: all)")
    ap.add_argument("--analyses", nargs="+", choices=hp.ANALYSES)
    ap.add_argument("--programs", nargs="+")
    ap.add_argument("--n-bootstrap", type=int, default=None)
    ap.add_argument("--out-root", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = hp.load_config(args.config)
    out_root = args.out_root or hp.default_out_root()
    out_dir = Path(out_root) / hp.run_dir_name(cfg)
    cohorts = hp.cohort_keys(cfg, args.cohorts)
    analyses = args.analyses or cfg["analyses"]["names"]

    if args.dry_run:
        data = hp.load_inputs(cfg, args.programs, need_embeddings=True)
        plan = hp.dry_run_plan(cfg, data, cohorts, analyses)
        print(format_plan(plan, cfg, data.timings, out_dir))
        return 0

    out_dir.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    try:
        summary = hp.run_protocol(cfg, out_dir, cohorts=cohorts, analyses=analyses, programs=args.programs,
                                  n_bootstrap=args.n_bootstrap, log=lambda m: print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True))
        summary = dict(status="complete", completed_utc=hp.utc_stamp(), **summary)
        summary["elapsed_s"] = time.time() - t0
        summary["peak_rss_gb"] = _rss_gb()
        hp.write_json(out_dir / COMPLETE_NAME, summary)            # LAST, only on success
    except BaseException as exc:                                    # noqa: BLE001
        try:
            (out_dir / "abort_traceback.txt").write_text(traceback.format_exc())
            mark_aborted(out_dir, f"{type(exc).__name__}: {exc}")
        finally:
            pass
        raise
    print(f"run complete: {out_dir}  elapsed={time.time() - t0:.0f}s peak_rss={_rss_gb():.2f}GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
