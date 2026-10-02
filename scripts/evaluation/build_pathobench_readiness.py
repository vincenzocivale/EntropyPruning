#!/usr/bin/env python
"""Merge the per-dataset PathoBench readiness audits into ONE registry (CPU-only, reads/writes CSVs only).

  python scripts/evaluation/build_pathobench_readiness.py            # writes a NEW unified_<UTC> dir, the tracked snapshot and README
Outputs (fresh dir under $EAF_WSI_ROOT/results/audits/pathobench_readiness/): pathobench_dataset_readiness.csv,
pathobench_task_readiness.csv, pathobench_missing_data.csv, pathobench_manifest_index.csv, RUN_COMPLETE.json.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.wsi_pipeline.cpu_only import enforce_cpu_only  # noqa: E402

enforce_cpu_only()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

from src.wsi_pipeline import pathobench_readiness_registry as reg  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=os.environ.get("EAF_WSI_ROOT"))
    ap.add_argument("--dirs", nargs="+", default=list(reg.DEFAULT_DIRS), help="per-dataset dir names (superseded dirs are never included by default)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--readme", default=str(REPO / "docs" / "pathobench_readiness.md"))
    ap.add_argument("--snapshot", default=str(REPO / "configs" / "registry" / "pathobench_readiness_v1.csv"))
    ap.add_argument("--catalog", default=str(REPO / "docs" / "wsi_dataset_catalog.md"), help="catalog whose readiness marker blocks are regenerated")
    ap.add_argument("--overrides", nargs="*", default=list(reg.DEFAULT_OVERRIDES), help="per-dataset dirs whose rows explicitly REPLACE same-key rows (recorded)")
    ap.add_argument("--no-repo-outputs", action="store_true", help="do not write README/snapshot/catalog (tests)")
    a = ap.parse_args(argv)
    if not a.root:
        ap.error("EAF_WSI_ROOT / --root required")
    root = Path(a.root)
    base = root / "results" / "audits" / "pathobench_readiness"
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(a.out_dir) if a.out_dir else base / f"unified_{ts}"
    res = reg.build_unified(base, out, root, a.dirs, a.overrides)
    if res["problems"]:
        print("PROBLEMS:\n  " + "\n  ".join(res["problems"]))
    sha = None
    if not a.no_repo_outputs:
        sha = reg.write_snapshot(a.snapshot, res["task_rows"])
        Path(a.readme).write_text(reg.render_readme(res["dataset_rows"], res["task_rows"]))
        cat = Path(a.catalog)
        if cat.is_file():
            cat.write_text(reg.sync_catalog_text(cat.read_text(), res["task_rows"]))
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    (out / "RUN_COMPLETE.json").write_text(json.dumps({
        "status": "complete" if not res["problems"] else "complete_with_problems",
        "completed_utc": datetime.now(timezone.utc).isoformat(), "cpu_only": True, "gpu_used": False,
        "source_dirs": a.dirs, "override_dirs": a.overrides, "superseded_rows": res["superseded"], "n_datasets": len(res["dataset_rows"]), "n_tasks": len(res["task_rows"]),
        "task_state_counts": res["counts"], "dataset_state_counts": res["dataset_counts"],
        "manifests_verified": not any("manifest" in p or "sha256" in p or "n_rows" in p for p in res["problems"]),
        "n_manifests": len(res["manifest_rows"]), "problems": res["problems"], "git_sha": git,
        "snapshot_sha256": sha, "states_allowed": list(reg.pr.STATES)}, indent=2))
    print(json.dumps({"out_dir": str(out), "tasks": res["counts"], "datasets": res["dataset_counts"],
                      "n_manifests": len(res["manifest_rows"]), "problems": len(res["problems"])}, indent=2))
    return 1 if res["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
