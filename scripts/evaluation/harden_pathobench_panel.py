#!/usr/bin/env python
"""CPU-only hardening of a finished PathoBench panel run. Writes ONLY a new sibling dir
<run name>__hardening_v1/ (never overwritten); the source run is sha256-verified unchanged.

  python scripts/evaluation/harden_pathobench_panel.py --run-dir <run_dir> [--out-dir DIR] [--config TOML]
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline.cpu_only import enforce_cpu_only  # noqa: E402

enforce_cpu_only()

import argparse  # noqa: E402
import json  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

from src.wsi_pipeline import pathobench_hardening as ph  # noqa: E402
from src.wsi_pipeline import pathobench_panel as pp  # noqa: E402
from src.wsi_pipeline.cpu_only import assert_no_cuda_initialised  # noqa: E402


def run(run_dir: Path, out_dir: Path | None = None, config: Path | None = None, panel_config: Path | None = None) -> Path:
    run_dir = Path(run_dir).resolve()
    if not (run_dir / "RUN_COMPLETE.json").exists():
        raise SystemExit(f"{run_dir} has no RUN_COMPLETE.json")
    cfg = ph.load_config(config)
    out = Path(out_dir) if out_dir else run_dir.parent / (run_dir.name + cfg["hardening"]["run_suffix"])
    if out.exists():
        raise SystemExit(f"{out} already exists; refusing to overwrite")
    before = ph.sha256_tree(run_dir)
    res = ph.compute(run_dir, cfg, pp.load_panel_config(panel_config))
    after = ph.sha256_tree(run_dir)
    unchanged = before == after
    if not unchanged:
        raise SystemExit("source run changed during hardening (should be impossible)")
    out.mkdir(parents=True, exist_ok=False)          # never overwrite (created only after the reproduction check passed)
    df = res["table"]
    df[ph.TASK_COLS].to_csv(out / "hardening_task_table.csv", index=False)
    ph.family_table(df, cfg["multiplicity"]["family_primary"]).to_csv(out / "hardening_family_table.csv", index=False)
    summ = ph.make_summary(res, cfg, source_run=str(run_dir), source_unchanged=unchanged, config_path=str(config or ph.DEFAULT_CONFIG))
    (out / "hardening_summary.json").write_text(json.dumps(summ, indent=2, default=str))
    (out / "hardening_summary.md").write_text(ph.summary_markdown(res, summ, cfg))
    assert_no_cuda_initialised()
    (out / "RUN_COMPLETE.json").write_text(json.dumps({
        "status": "complete", "completed_utc": datetime.now(timezone.utc).isoformat(), "source_run": str(run_dir),
        "source_run_unchanged": True, "cpu_only": True, "gpu_used": False, "bh_family_sizes": summ["bh_family_sizes"],
        "reproduces_source_ci": summ["reproduces_source_ci"], "conclusion_supported": summ["conclusion_supported"]}, indent=2))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--panel-config", type=Path, default=None)
    a = ap.parse_args(argv)
    print(f"wrote {run(a.run_dir, a.out_dir, a.config, a.panel_config)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
