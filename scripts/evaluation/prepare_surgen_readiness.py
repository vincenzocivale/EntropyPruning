#!/usr/bin/env python
"""CPU-only SURGEN (SR386) readiness under the shared PathoBench readiness contract.

Re-verifies every raw .czi (metadata only), excludes truncated downloads, maps the 5 official PathoBench splits to
the raw slides (exact slide id), freezes deterministic manifests and writes the four contract CSVs plus
RUN_COMPLETE.json into NEW directories:
    $EAF_WSI_ROOT/results/audits/pathobench_readiness/surgen/
    $EAF_WSI_ROOT/manifests/pathobench_readiness_v1/surgen/
Never extracts tiles/features, never trains, never uses a GPU, never modifies or re-downloads raw data.

    export EAF_WSI_ROOT=<path-to-WSI-store> OMP_NUM_THREADS=8
    python scripts/evaluation/prepare_surgen_readiness.py --czi-site-packages <isolated venv>/lib/python3.11/site-packages
    python scripts/evaluation/prepare_surgen_readiness.py --check-runtime     # is pylibCZIrw importable HERE?
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.wsi_pipeline.cpu_only import enforce_cpu_only  # noqa: E402

enforce_cpu_only()  # BEFORE anything that could import torch

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

from src.wsi_pipeline import surgen_readiness as sr  # noqa: E402
from src.wsi_pipeline.pathobench_readiness import (  # noqa: E402
    DATASET_COLUMNS, MANIFEST_INDEX_COLUMNS, MIN_COVERAGE, sha256_file, write_manifest, write_readiness_outputs)

AUDIT_REL = Path("results/audits/pathobench_readiness/surgen")
MANIFEST_REL = Path("manifests/pathobench_readiness_v1/surgen")
PREVIOUS_AUDIT_JSON = Path("results/audits/surgen_readiness/surgen_readiness_audit.json")


def read_split(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _one_metadata(path: str) -> dict:
    from src.wsi_pipeline import czi_reader as cr

    try:
        m = cr.read_czi_metadata(path)
        m["open_ok"], m["error"] = True, None
    except Exception as exc:  # a per-slide failure must not abort the run
        m = {"path": path, "open_ok": False, "error": repr(exc)[:300], "warnings": []}
        try:
            m["file_size_bytes"] = os.stat(path).st_size
        except OSError:
            pass
    return m


def collect_metadata(paths: list[Path], workers: int) -> list[dict]:
    if workers <= 1:
        return [_one_metadata(str(p)) for p in paths]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_one_metadata, [str(p) for p in paths]))


def write_csv(path: Path, columns, rows) -> None:
    with open(path, "x", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(columns)
        for r in rows:
            w.writerow([r.get(c, "") for c in columns])


def previous_bytes_per_tile(root: Path) -> float:
    try:
        return float(json.loads((root / PREVIOUS_AUDIT_JSON).read_text())["estimates"]["rates"]["bytes_per_tile"])
    except Exception:
        return sr.DEFAULT_BYTES_PER_TILE


def run(args: argparse.Namespace) -> dict:
    root = Path(args.root or os.environ.get("EAF_WSI_ROOT", "")).expanduser()
    if not str(root) or not root.is_dir():
        raise SystemExit("EAF_WSI_ROOT must point to the WSI store (or pass --root)")
    out_dir = Path(args.out_dir) if args.out_dir else root / AUDIT_REL
    man_dir = Path(args.manifest_dir) if args.manifest_dir else root / MANIFEST_REL
    for d in (out_dir, man_dir):
        if d.exists() and any(d.iterdir()):
            raise SystemExit(f"{d} already exists and is not empty (refusing to overwrite; outputs go to NEW dirs only)")

    runtime = sr.runtime_check()  # BEFORE the isolated venv is appended: reports the CURRENT interpreter
    for sp in args.czi_site_packages:
        if sp not in sys.path:
            sys.path.append(sp)  # APPEND: never shadows eaf_env packages
    from src.wsi_pipeline import czi_reader as cr

    if not cr.backend_available():
        raise SystemExit("pylibCZIrw not importable even with --czi-site-packages; cannot verify the raw slides")

    raw_dir = root / sr.SUBSETS["raw_dir"]
    raw_files = sorted(p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".czi")
    fp_before = sr.raw_fingerprint(raw_files)
    stems: dict[str, list[Path]] = {}
    for p in raw_files:
        stems.setdefault(p.stem, []).append(p)
    ids = sorted(stems)

    # ---- (1) verify every raw slide
    t0 = time.time()
    metas = collect_metadata([stems[s][0] for s in ids], args.workers)
    verif = []
    for sid, m in zip(ids, metas):
        v = sr.verification_row(sid, sr.rel_to_root(stems[sid][0], root), m)
        v["_meta"] = m
        verif.append(v)
    all_split_slides = set()
    for task in sr.TASKS:
        all_split_slides |= {r["slide_id"] for r in read_split(root / sr.SUBSETS["splits"] / task / "k=all.tsv")}
    sr.apply_blockers_to_needed(verif, {v["slide_id"]: v["blockers"].split(";") if v["blockers"] else [] for v in verif}, all_split_slides)
    slides_info = {v["slide_id"]: {"readable": v["readable"], "n_files": len(stems[v["slide_id"]])} for v in verif}
    verif_by = {v["slide_id"]: v for v in verif}
    readable_ids = sorted(s for s, i in slides_info.items() if i["readable"])

    # ---- (4) mapping of the 5 splits
    splits, mapping, folds, counts, split_sha = {}, {}, {}, {}, {}
    slide_tasks: dict[str, list[str]] = {}
    for task, (_, ttype) in sr.TASKS.items():
        p = root / sr.SUBSETS["splits"] / task / "k=all.tsv"
        splits[task] = read_split(p)
        split_sha[task] = sha256_file(p)
        mapping[task] = sr.map_task(splits[task], slides_info)
        folds[task] = sr.fold_summary(splits[task])
        counts[task] = sr.task_counts(task, ttype, splits[task])
        for s in mapping[task]["mapped_readable"]:
            slide_tasks.setdefault(s, []).append(task)
    needed = set(slide_tasks)

    # ---- (5) freeze manifests
    man_dir.mkdir(parents=True, exist_ok=True)
    frozen: dict[str, dict] = {}

    def freeze(name: str, rows: list[dict], columns, split_sha_str: str = "") -> str:
        sha = write_manifest(man_dir / name, rows, columns, sort_key=("slide_id",))
        frozen[name] = {"n_rows": len(rows), "sha256": sha, "columns": columns, "split_sha256": split_sha_str}
        return sha

    slide_rows = [{**v, "mpp_x": v["mpp_x"], "mpp_y": v["mpp_y"]} for v in verif]
    main_rows = sr.build_manifest_rows(slide_rows, slide_tasks)
    all_split_sha = ";".join(f"{t}={split_sha[t]}" for t in sr.TASKS)
    main_sha = freeze("surgen_manifest.csv", main_rows, sr.MANIFEST_COLUMNS, all_split_sha)
    bpt = previous_bytes_per_tile(root)
    plan_rows = sr.build_plan_rows(slide_rows, bpt, args.tissue_fraction, needed)
    freeze("surgen_extraction_plan.csv", plan_rows, sr.PLAN_COLUMNS)
    excluded = sr.build_excluded_rows(verif, slide_tasks_all(splits))
    freeze("surgen_excluded_slides.csv", excluded, sr.EXCLUDED_COLUMNS, all_split_sha)
    freeze("surgen_trident_custom_list.csv", [{"slide_id": s, "wsi": f"{s}.czi"} for s in sorted(needed)],
           sr.TRIDENT_LIST_COLUMNS, all_split_sha)
    raw_rel = {s: verif_by[s]["raw_path"] for s in ids}
    task_manifest_rel = {}
    for task in sr.TASKS:
        rows = sr.build_task_manifest_rows(task, splits[task], set(mapping[task]["mapped_readable"]), raw_rel)
        name = f"surgen_{task}_manifest.csv"
        freeze(name, rows, sr.TASK_MANIFEST_COLUMNS, split_sha[task])
        task_manifest_rel[task] = (MANIFEST_REL / name).as_posix()

    # ---- readiness rows
    plan_by = {p["slide_id"]: p for p in plan_rows}
    ok = [v["_meta"] for v in verif if v["readable"]]
    mpps = [float(m["mpp_x"]) for m in ok]
    mpp_status = (f"ok: {len(ok)}/{len(ok)} readable slides have isotropic mpp {min(mpps):.4f}-{max(mpps):.4f} um/px "
                  f"(20x = 0.5 um/px needs downsample ~{0.5 / (sum(mpps) / len(mpps)):.3f}: level 2 + resize)")
    cmds = sr.gpu_commands(len(needed))
    next_command = " && ".join(cmds)
    task_rows = []
    for task in sr.TASKS:
        ts = [plan_by[s] for s in mapping[task]["mapped_readable"] if s in plan_by]
        de = sr.disk_estimate(sum(p["est_tiles"] for p in ts), len(ts), bpt)
        task_rows.append(sr.task_row(task, mapping[task], counts[task], folds[task], task_manifest_rel[task], next_command,
                                     de["total_gb"], mpp_status, len(needed)))
    needed_plan = [plan_by[s] for s in needed if s in plan_by]
    de_needed = sr.disk_estimate(sum(p["est_tiles"] for p in needed_plan), len(needed_plan), bpt)
    de_all = sr.disk_estimate(sum(p["est_tiles"] for p in plan_rows), len(plan_rows), bpt)
    n_unread = len(ids) - len(readable_ids)
    dataset_row = {
        "dataset": sr.DATASET, "raw_available": "yes", "raw_format": "czi", "n_raw_slides": len(ids),
        "n_raw_slides_readable": len(readable_ids), "n_split_slides": len(all_split_slides), "mapped_slides": len(needed),
        "coverage": round(len(needed) / len(all_split_slides), 5), "mpp_status": mpp_status,
        "manifest_path": (MANIFEST_REL / "surgen_manifest.csv").as_posix(), "manifest_sha256": main_sha,
        "cache_full_status": "absent", "cache_eaf_status": "absent", "blocker": "",
        "readiness": "ready_for_gpu_extraction", "next_command": next_command,
        "disk_estimate_gb": round(de_needed["total_gb"], 2),
        "notes": (f"{n_unread} truncated slides excluded ({','.join(v['slide_id'] for v in verif if not v['readable'])}); "
                  f"cache key {sr.CACHE_KEY}; ESTIMATES: {sum(p['est_tiles'] for p in needed_plan)} tiles for the {len(needed)} "
                  f"slides needed by the 5 tasks (all readable: {sum(p['est_tiles'] for p in plan_rows)}), total cache footprint "
                  f"{de_needed['total_gb']:.1f} GB (all readable {de_all['total_gb']:.1f} GB): {de_needed}; "
                  f"{sr.GPU_UNDETERMINED_NOTES}"),
    }
    assert list(dataset_row) == list(DATASET_COLUMNS)
    from datetime import datetime as _dt

    frozen_utc = _dt.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    index_rows = [{"dataset": sr.DATASET, "manifest_path": (MANIFEST_REL / n).as_posix(), "n_rows": f["n_rows"], "sha256": f["sha256"],
                   "columns": ";".join(f["columns"]), "frozen_utc": frozen_utc, "split_sha256": f["split_sha256"]}
                  for n, f in sorted(frozen.items())]
    assert list(index_rows[0]) == list(MANIFEST_INDEX_COLUMNS)
    miss = sr.missing_rows(excluded)
    write_readiness_outputs(out_dir, [dataset_row], task_rows, miss, index_rows)

    # ---- supplementary audit outputs (new files in the new dir)
    write_csv(out_dir / "surgen_slide_verification.csv", sr.VERIFICATION_COLUMNS, verif)
    (out_dir / "surgen_next_commands.sh").write_text(
        "#!/usr/bin/env bash\n# NOT executed by the audit. Run on a GPU host, one command at a time (each stage is resumable).\nset -euo pipefail\n"
        + "\n".join(cmds) + "\n")
    mapping_json = {t: {**{k: v for k, v in mapping[t].items()}, "class_or_event_counts": counts[t], "folds": folds[t],
                        "split_sha256": split_sha[t]} for t in sr.TASKS}
    (out_dir / "surgen_mapping_summary.json").write_text(json.dumps(mapping_json, indent=2, default=str))

    fp_after = sr.raw_fingerprint(raw_files)
    result = {
        "status": "complete", "completed_utc": datetime.now(timezone.utc).isoformat(), "cpu_only": True, "gpu_used": False,
        "raw_data_unchanged": fp_before == fp_after, "raw_fingerprint_before": fp_before, "raw_fingerprint_after": fp_after,
        "n_tasks": len(task_rows), "os_status": sr.STATUS_OS, "runtime_check": runtime,
        "n_raw_slides": len(ids), "n_readable": len(readable_ids), "excluded": [e["slide_id"] for e in excluded],
        "coverage": {t: f"{mapping[t]['mapped_cases']}/{mapping[t]['split_cases']}={mapping[t]['coverage']:.5f}" for t in sr.TASKS},
        "manifest_sha256": {n: f["sha256"] for n, f in sorted(frozen.items())},
        "metadata_wall_s": round(time.time() - t0, 1), "out_dir": str(out_dir), "manifest_dir": str(man_dir),
    }
    (out_dir / "RUN_COMPLETE.json").write_text(json.dumps(result, indent=2, default=str))
    return result


def slide_tasks_all(splits: dict[str, list[dict]]) -> dict[str, list[str]]:
    """slide_id -> tasks whose split lists it (used for the excluded-slides report, independent of readability)."""
    out: dict[str, list[str]] = {}
    for task, rows in splits.items():
        for r in rows:
            out.setdefault(r["slide_id"], []).append(task)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None, help="WSI store root (default: $EAF_WSI_ROOT)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--manifest-dir", default=None)
    ap.add_argument("--czi-site-packages", action="append", default=[], help="isolated venv site-packages to APPEND to sys.path")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tissue-fraction", type=float, default=sr.DEFAULT_TISSUE_FRACTION, help="assumed tissue fraction (ESTIMATE)")
    ap.add_argument("--check-runtime", action="store_true", help="only report whether pylibCZIrw is importable in this interpreter")
    args = ap.parse_args(argv)
    if args.check_runtime:
        info = sr.runtime_check()
        print(json.dumps(info, indent=2))
        if not info["pylibCZIrw_importable"]:
            print(f"\nNOT importable here. Run in the runtime env: {info['install_command']}")
        return 0
    res = run(args)
    from src.wsi_pipeline.cpu_only import assert_no_cuda_initialised

    assert_no_cuda_initialised()
    print(json.dumps({k: res[k] for k in ("status", "n_raw_slides", "n_readable", "excluded", "coverage", "raw_data_unchanged")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
