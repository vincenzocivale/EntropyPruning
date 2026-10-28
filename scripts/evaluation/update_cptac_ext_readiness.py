#!/usr/bin/env python
"""Per-dataset readiness rows of the CPTAC extended DICOM cohorts AFTER the DICOM adapter (CPU only; writes a NEW audit dir).

Starts from the header-only audit rows (``results/audits/pathobench_readiness/cptac_ext`` + the accepted OV v2 mapping,
``cptac_ov_mapping_v2``) and rewrites only what changed and was verified on 2026-10-20:

* decoder: ``blocked_data`` ("no DICOM SM decoder") is resolved (OpenSlide 4.0.1 + ``src/wsi_pipeline/dicom_sm.py``);
* cache status of the two arms the registry tracks, measured on disk: Full = ``caches/wsi_eaf/cptac_v1_ext/titan``, EAF =
  ``.../src01_keep15``; per task ``complete`` when >= 98% of the task's split slides have a complete embedding in the cache,
  ``partial`` when some, else ``absent``; state ``ready`` when both are complete, else ``ready_for_gpu_extraction``.

Facts about staging/tiling (slides verified, tiles) come from ``manifests/cptac_v1_ext/{stage_provenance,geometry_summary}.json`` and
are quoted in the notes; nothing is assumed (a missing file aborts). The unified registry takes the new dir as an override
(``pathobench_readiness_registry.DEFAULT_OVERRIDES``); to refresh the states after the extraction finished::

    python scripts/evaluation/update_cptac_ext_readiness.py --name cptac_ext_ready_v2     # then point DEFAULT_OVERRIDES at it
    python scripts/evaluation/build_pathobench_readiness.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.wsi_pipeline import pathobench_readiness as pr  # noqa: E402

NEXT_COMMAND = ("LOG=$EAF_WSI_ROOT/logs/wsi_baselines_v1/cptac_ext_<ts> nohup setsid bash scripts/runs/cptac_v1_ext_gpu_chain.sh  "
                "(Full CONCH v1.5 + TITAN, Tile-EAF src02_keep15 + WSI-EAF src01_keep15, EAGLE original + EAGLE+Virchow2 Tile-EAF; "
                "every stage through scripts/ops/gpu_job.py); then evaluate_pathobench_extension.py --group cptac_ext")
SOURCE_DIRS = ("cptac_ext", "cptac_ov_mapping_v2")
SPLITS = Path("datasets/downstream/wsi_level/pathobench_v1/splits")
FAMILY = {"cptac_ccrcc": "cptac_ccrcc", "cptac_gbm": "cptac_gbm", "cptac_hnscc": "cptac_hnsc", "cptac_ov": "cptac_ov",
          "cptac_pda": "cptac_pda", "cptac_ucec": "cptac_ucec"}


def embedding_complete(cache: Path, slide_id: str) -> bool:
    p = cache / f"{slide_id}.npyd"
    try:
        return bool(json.loads((p / "metadata.json").read_text()).get("complete", False)) and (p / "slide_embedding.npy").is_file()
    except (OSError, ValueError):
        return False


def split_slides(root: Path, family: str, task: str) -> list[str]:
    with open(root / SPLITS / family / task / "k=all.tsv", newline="", encoding="utf-8") as fh:
        return [r["slide_id"] for r in csv.DictReader(fh, delimiter="\t")]


def status(n_ok: int, n: int) -> str:
    return "complete" if n and n_ok / n >= pr.MIN_COVERAGE else ("partial" if n_ok else "absent")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("EAF_WSI_ROOT"))
    ap.add_argument("--name", default="cptac_ext_ready_v1", help="NEW audit dir name under results/audits/pathobench_readiness (never overwritten)")
    ap.add_argument("--cache-key", default="cptac_v1_ext")
    a = ap.parse_args(argv)
    if not a.root:
        ap.error("EAF_WSI_ROOT / --root required")
    root = Path(a.root)
    base = root / "results/audits/pathobench_readiness"
    man = root / "manifests" / a.cache_key
    stage = json.loads((man / "stage_provenance.json").read_text())
    geo = json.loads((man / "geometry_summary.json").read_text())
    if stage["n_skipped"] or geo["no_coords"] or geo["empty_coords"]:
        raise SystemExit(f"staging/tiling not clean: skipped={stage['n_skipped']} no_coords={geo['no_coords']} empty={geo['empty_coords']}")
    caches = root / "caches/wsi_eaf" / a.cache_key
    facts = (f"decoder_ok=True (OpenSlide 4.0.1 + src/wsi_pipeline/dicom_sm.py; JPEG 2000 YBR_ICT colour fix; 3 damaged coarse levels dropped); "
             f"staged+verified {stage['n_ok']}/{stage['n_expected']} split slides, TRIDENT 20x/512 px GrandQC, {geo['n_tiles_total']} tiles, "
             f"geometry audit clean (patch_size_level0 per slide: {geo['titan_patch_size_lv0_values']}); registry cache key {a.cache_key}")
    task_src = []
    ds_src = []
    for d in SOURCE_DIRS:
        task_src += pr.read_rows(base / d / "pathobench_task_readiness.csv")
        ds_src += pr.read_rows(base / d / "pathobench_dataset_readiness.csv")
    # the OV rows of the header-only audit are superseded by the accepted-mapping v2 rows (same as DEFAULT_OVERRIDES did)
    task_src = [r for r in task_src if r["dataset"] != "cptac_ov"] + [r for r in pr.read_rows(base / "cptac_ov_mapping_v2/pathobench_task_readiness.csv")]
    task_src = [r for r in dict(((r["dataset"], r["task"]), r) for r in task_src).values() if r["dataset"] in FAMILY]
    ds_src = [r for r in dict((r["dataset"], r) for r in ds_src if r["dataset"] != "cptac_ov").values() if r["dataset"] in FAMILY] \
        + pr.read_rows(base / "cptac_ov_mapping_v2/pathobench_dataset_readiness.csv")
    tasks, per_ds = [], {}
    for r in sorted(task_src, key=lambda r: (r["dataset"], r["task"])):
        ids = split_slides(root, FAMILY[r["dataset"]], r["task"])
        full = sum(embedding_complete(caches / "titan", s) for s in ids)
        eaf = sum(embedding_complete(caches / "src01_keep15", s) for s in ids)
        cf, ce = status(full, len(ids)), status(eaf, len(ids))
        ready = cf == ce == "complete"
        notes = str(r["notes"]).replace("decoder_ok=False", "decoder_ok=True")
        row = {**r, "cache_full_status": cf, "cache_eaf_status": ce, "blocker": "", "readiness": "ready" if ready else "ready_for_gpu_extraction",
               "next_command": "" if ready else NEXT_COMMAND, "disk_estimate_gb": r.get("disk_estimate_gb", ""),
               "notes": f"{notes}; {facts}; split slides with a complete embedding: Full {full}/{len(ids)}, EAF {eaf}/{len(ids)}"}
        tasks.append(row)
        agg = per_ds.setdefault(r["dataset"], {"full": 0, "eaf": 0, "n": 0})
        agg["full"] += full
        agg["eaf"] += eaf
        agg["n"] += len(ids)
    datasets = []
    for r in sorted(ds_src, key=lambda r: r["dataset"]):
        ts = [t for t in tasks if t["dataset"] == r["dataset"]]
        ready = all(t["readiness"] == "ready" for t in ts)
        agg = per_ds[r["dataset"]]
        datasets.append({**r, "cache_full_status": ts[0]["cache_full_status"] if len({t["cache_full_status"] for t in ts}) == 1 else "partial",
                         "cache_eaf_status": ts[0]["cache_eaf_status"] if len({t["cache_eaf_status"] for t in ts}) == 1 else "partial",
                         "blocker": "", "readiness": "ready" if ready else "ready_for_gpu_extraction",
                         "next_command": "" if ready else NEXT_COMMAND,
                         "notes": f"{str(r['notes']).replace('decoder_ok=False', 'decoder_ok=True')}; {facts}"})
    mi = []
    for d in SOURCE_DIRS:
        mi += [m for m in pr.read_rows(base / d / "pathobench_manifest_index.csv") if m["dataset"] in FAMILY]
    mi = [m for m in mi if not (m["dataset"] == "cptac_ov" and "readiness_v1" in m["manifest_path"])]
    paths = pr.write_readiness_outputs(base / a.name, datasets, tasks, [], mi)
    states = {s: sum(t["readiness"] == s for t in tasks) for s in pr.STATES}
    (base / a.name / "RUN_COMPLETE.json").write_text(json.dumps({"status": "complete", "cpu_only": True, "n_tasks": len(tasks),
                                                                  "states": states, "source_dirs": list(SOURCE_DIRS), "cache_key": a.cache_key}, indent=2) + "\n")
    print(json.dumps({"dir": str(base / a.name), "n_tasks": len(tasks), "n_datasets": len(datasets), "states": states}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
