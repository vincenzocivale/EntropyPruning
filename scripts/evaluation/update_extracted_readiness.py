#!/usr/bin/env python
"""Refresh the readiness rows of datasets whose Full + EAF caches were built AFTER their readiness audit (CPU only; writes a NEW audit dir).

Same rule as ``update_cptac_ext_readiness.py``: per task, ``complete`` when >= 98% of the task's split slides have a complete
embedding in ``caches/wsi_eaf/<cache_key>/titan`` (Full) and ``.../src01_keep15`` (EAF), ``partial`` when some, else ``absent``;
state ``ready`` when both are complete, else the source state is kept. Everything else in the source rows is unchanged.

    python scripts/evaluation/update_extracted_readiness.py --name extracted_ready_v1 \
        --spec surgen_sr386:sr386_:surgen_v1:surgen_v2 --spec valentino_braf_missoni:crc_outcomes:valentino_braf_v1:valentino_ready_v3
    python scripts/evaluation/build_pathobench_readiness.py --dirs surgen_v2 dhmc_luad dhmc_ccrcc cptac_ext panda valentino_ready_v3 \
        --overrides cptac_ext_ready_v2 extracted_ready_v1

``--spec dataset:split_family:cache_key:source_audit_dir`` (repeatable).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.wsi_pipeline import pathobench_readiness as pr  # noqa: E402
from update_cptac_ext_readiness import embedding_complete, split_slides, status  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("EAF_WSI_ROOT"))
    ap.add_argument("--name", required=True, help="NEW audit dir name under results/audits/pathobench_readiness (never overwritten)")
    ap.add_argument("--spec", action="append", required=True, help="dataset:split_family:cache_key:source_audit_dir")
    a = ap.parse_args(argv)
    if not a.root:
        ap.error("EAF_WSI_ROOT / --root required")
    root = Path(a.root)
    base = root / "results/audits/pathobench_readiness"
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    datasets, tasks, mi = [], [], []
    for spec in a.spec:
        dataset, family, key, src = spec.split(":")
        caches = root / "caches/wsi_eaf" / key
        trows = [r for r in pr.read_rows(base / src / "pathobench_task_readiness.csv") if r["dataset"] == dataset]
        drows = [r for r in pr.read_rows(base / src / "pathobench_dataset_readiness.csv") if r["dataset"] == dataset]
        if not trows or len(drows) != 1:
            raise SystemExit(f"{spec}: expected task rows and exactly one dataset row in {src}")
        mine = []
        for r in sorted(trows, key=lambda r: r["task"]):
            ids = split_slides(root, family, r["task"])
            full = sum(embedding_complete(caches / "titan", s) for s in ids)
            eaf = sum(embedding_complete(caches / "src01_keep15", s) for s in ids)
            cf, ce = status(full, len(ids)), status(eaf, len(ids))
            ready = cf == ce == "complete"
            mine.append({**r, "cache_full_status": cf, "cache_eaf_status": ce,
                         "readiness": "ready" if ready else r["readiness"], "next_command": "" if ready else r["next_command"],
                         "notes": f"{r['notes']}; caches measured {today} ({key}): split slides with a complete embedding Full {full}/{len(ids)}, EAF {eaf}/{len(ids)}"})
        tasks += mine
        d = drows[0]
        ok = all(t["readiness"] == "ready" for t in mine)
        cfs, ces = {t["cache_full_status"] for t in mine}, {t["cache_eaf_status"] for t in mine}
        datasets.append({**d, "cache_full_status": cfs.pop() if len(cfs) == 1 else "partial",
                         "cache_eaf_status": ces.pop() if len(ces) == 1 else "partial",
                         "readiness": "ready" if ok else d["readiness"], "next_command": "" if ok else d["next_command"],
                         "notes": f"{d['notes']}; Full + EAF caches complete for every task ({key}, measured {today})" if ok else d["notes"]})
        mi += [m for m in pr.read_rows(base / src / "pathobench_manifest_index.csv") if m["dataset"] == dataset]
    paths = pr.write_readiness_outputs(base / a.name, datasets, tasks, [], mi)
    states = {s: sum(t["readiness"] == s for t in tasks) for s in pr.STATES}
    (base / a.name / "RUN_COMPLETE.json").write_text(json.dumps({"status": "complete", "cpu_only": True, "n_tasks": len(tasks), "states": states,
                                                                  "specs": a.spec}, indent=2) + "\n")
    print(json.dumps({"dir": str(base / a.name), "n_tasks": len(tasks), "n_datasets": len(datasets), "states": states}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
