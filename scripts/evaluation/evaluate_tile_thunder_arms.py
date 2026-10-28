#!/usr/bin/env python3
"""Score frozen THUNDER embeddings of many arms (from extract_tile_thunder_arms.py) and publish them.

Evaluation-only, downstream heads only. For every (dataset, arm):

* linear probe -- identical protocol to evaluate_tile_thunder.py (results.csv rows ``full`` + the arm),
* kNN (THUNDER knn task), SimpleShot few-shot (THUNDER simple_shot, official 1000 episodes / shot),
* calibration of the linear probe (THUNDER ECE, M=5; NLL),
* paired test-set bootstrap of Delta balanced accuracy / Delta AUROC vs the reference arm (Full),
* embedding fidelity vs Full on the test split (cosine, linear CKA).

Each ``--variant VARIANT_ID=ARM`` is a registry variant of ``--experiment-id``; its canonical result dir
gets run.json, results.csv (evaluate_tile_thunder.py schema + extra columns), knn.csv, fewshot.csv,
calibration.csv, fidelity.csv, bootstrap.csv and summary.json. No timing is recorded (shared GPUs).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

RESULT_FIELDS = [
    "dataset", "arm", "model", "classifier", "n_classes", "class_names", "keep_ratio",
    "prune_layer", "embedding_seconds", "images_per_second", "C",
    "accuracy", "balanced_accuracy", "macro_f1", "auroc", "auroc_ovr_macro",
    "method", "arm_name", "mean_patch_tokens", "gmacs_per_tile", "host",
]


def _load(emb_dir: Path, dataset: str, arm: str, split: str) -> np.ndarray:
    return np.load(emb_dir / dataset / arm / f"{split}.npy")


def _labels(emb_dir: Path, dataset: str, split: str) -> np.ndarray:
    return np.load(emb_dir / dataset / f"labels_{split}.npy")


def score_unit(src_dir: str, dataset: str, arm: str, base: str, scratch: str, tasks: list[str], threads: int) -> str:
    """Linear probe + kNN + few-shot + calibration for one (dataset, arm) of ``src_dir``. Cached in scratch."""
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    import torch

    torch.set_num_threads(threads)
    from src.evaluation import tile_probe_suite as ps

    out = Path(scratch) / dataset / f"{arm}.json"
    if out.exists():
        return str(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    src = Path(src_dir)
    meta = json.loads((src / dataset / "meta.json").read_text())
    n_classes = int(meta["n_classes"])
    X = {s: _load(src, dataset, arm, s) for s in ("train", "val", "test")}
    y = {s: _labels(src, dataset, s) for s in ("train", "val", "test")}
    record: dict = {"dataset": dataset, "arm": arm, "n_classes": n_classes, "source": str(src)}
    start = time.time()
    if "linear" in tasks:
        metrics, proba, classes = ps.linear_probe(X["train"], y["train"], X["val"], y["val"], X["test"], y["test"])
        np.save(out.with_suffix(".proba.npy"), proba.astype(np.float32))
        np.save(out.with_suffix(".classes.npy"), np.asarray(classes))
        record["linear"] = metrics
        record["calibration"] = {"ece_m5": ps.expected_calibration_error(proba, y["test"], classes),
                                 "nll": ps.negative_log_likelihood(proba, y["test"], classes)}
    if "knn" in tasks:
        record["knn"] = ps.knn_classification(X["train"], y["train"], X["val"], y["val"], X["test"], y["test"],
                                              n_classes=n_classes)
    if "fewshot" in tasks:
        split = json.loads((Path(base) / "data_splits" / f"{dataset}.json").read_text())
        few = split.get("train_few_shot")
        if few:
            record["fewshot"] = ps.simple_shot(X["train"], X["test"], y["test"], few, n_classes=n_classes)
    record["wall_seconds_cpu_job"] = time.time() - start
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(out)
    return str(out)


def compare_unit(emb_dir: str, ref_dir: str, dataset: str, arm: str, scratch: str, ref_scratch: str, n_boot: int,
                 seed: int, threads: int) -> str:
    """Fidelity (test split) and paired bootstrap of one arm vs the reference 'full' arm."""
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(threads)
    from src.evaluation import tile_probe_suite as ps

    out = Path(scratch) / dataset / f"{arm}.compare.json"
    if out.exists():
        return str(out)
    y = _labels(Path(emb_dir), dataset, "test")
    if not np.array_equal(y, _labels(Path(ref_dir), dataset, "test")):
        raise RuntimeError(f"{dataset}: test labels of arm and reference differ (different split order?)")
    a = _load(Path(emb_dir), dataset, arm, "test")
    f = _load(Path(ref_dir), dataset, "full", "test")
    record: dict = {"dataset": dataset, "arm": arm}
    fid = {"linear_cka": ps.linear_cka(a, f)}
    if a.shape[1] == f.shape[1]:
        fid.update(ps.cosine_fidelity(a, f))
    record["fidelity"] = fid
    base_a, base_f = Path(scratch) / dataset / arm, Path(ref_scratch) / dataset / "full"
    pa, pf = Path(f"{base_a}.proba.npy"), Path(f"{base_f}.proba.npy")
    if pa.exists() and pf.exists():
        ca, cf = np.load(f"{base_a}.classes.npy"), np.load(f"{base_f}.classes.npy")
        if np.array_equal(ca, cf):
            record["bootstrap"] = ps.paired_bootstrap(y, np.load(pa), np.load(pf), ca, n_boot=n_boot, seed=seed)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(out)
    return str(out)


def _write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    fields = fields or sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    from src.wsi_pipeline.experiment_registry import prepare_experiment_run
    from src.wsi_pipeline.experiment_results import publish_run_summary

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--variant", action="append", required=True, help="VARIANT_ID=ARM_NAME (repeatable)")
    parser.add_argument("--experiment-registry", type=Path, default=None)
    parser.add_argument("--emb-dir", type=Path, required=True)
    parser.add_argument("--reference-emb-dir", type=Path, default=None,
                        help="Embedding dir holding the reference 'full' arm when it is another model (small FMs)")
    parser.add_argument("--base-data-folder", required=True)
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--tasks", nargs="+", default=["linear", "knn", "fewshot"])
    parser.add_argument("--scratch", type=Path, required=True, help="per-unit cache (deleted with the phase data)")
    parser.add_argument("--reference-scratch", type=Path, default=None,
                        help="scratch dir of the reference embedding dir (defaults to --scratch)")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--host", default="dune")
    parser.add_argument("--note", default="")
    parser.add_argument("--score-only", action="store_true",
                        help="only fill the per-unit scratch cache (no registry / canonical outputs); used by the "
                             "dune scheduler for per-dataset probe tasks before one final publish pass")
    args = parser.parse_args()

    from joblib import Parallel, delayed

    variants = [v.split("=", 1) for v in args.variant]
    arms_json = json.loads((args.emb_dir / "arms.json").read_text())
    arm_meta = arms_json["arms"]
    ref_meta = json.loads((args.reference_emb_dir / "arms.json").read_text())["arms"] if args.reference_emb_dir else arm_meta
    datasets = args.dataset or sorted(p.parent.name for p in args.emb_dir.glob("*/DONE"))
    for _, arm in variants:
        if arm not in arm_meta:
            raise KeyError(f"arm {arm!r} not in {args.emb_dir}/arms.json ({sorted(arm_meta)})")
    ref_dir = args.reference_emb_dir or args.emb_dir
    ref_scratch = args.reference_scratch or args.scratch
    arms = sorted({arm for _, arm in variants} - ({"full"} if ref_dir == args.emb_dir else set()))
    units = [(str(ref_dir), d, "full", str(ref_scratch)) for d in datasets]
    units += [(str(args.emb_dir), d, a, str(args.scratch)) for d in datasets for a in arms]
    print(f"[eval] {len(units)} scoring units over {len(datasets)} datasets", flush=True)
    Parallel(n_jobs=args.jobs, backend="loky", verbose=5)(
        delayed(score_unit)(src, d, a, args.base_data_folder, sc, args.tasks, args.threads) for src, d, a, sc in units)
    Parallel(n_jobs=args.jobs, backend="loky", verbose=5)(
        delayed(compare_unit)(str(args.emb_dir), str(ref_dir), d, a, str(args.scratch), str(ref_scratch), args.n_boot,
                              args.seed, args.threads) for d in datasets for a in arms)
    same_model = ref_dir == args.emb_dir
    if args.score_only:
        print(f"[eval] score-only: {len(units)} units cached in {args.scratch}", flush=True)
        return 0

    for variant_id, arm in variants:
        job = copy.copy(args)
        job.variant_id = variant_id
        job.arm = arm
        job.model_name = args.model_name or arms_json["info"].get("model_name")
        job.embedding_dir = str(args.emb_dir)
        job.reference_embedding_dir = str(ref_dir)
        run = prepare_experiment_run(job, family="tile_eaf", stage="evaluation")
        rows, knn_rows, few_rows, cal_rows, fid_rows, boot_rows = [], [], [], [], [], []
        meta_a = arm_meta[arm]
        for d in datasets:
            dmeta = json.loads((args.emb_dir / d / "meta.json").read_text())
            rmeta = json.loads((ref_dir / d / "meta.json").read_text())
            ref = json.loads((ref_scratch / d / "full.json").read_text())
            pairs = [("full", ref, ref_meta["full"], rmeta["mean_patch_tokens"].get("full", ""))]
            if not (arm == "full" and same_model):
                mine = json.loads((args.scratch / d / f"{arm}.json").read_text())
                pairs.append(("pruned" if same_model else arm, mine, meta_a, dmeta["mean_patch_tokens"].get(arm, "")))
            for label, rec, meta, tokens in pairs:
                lin = rec.get("linear", {})
                rows.append({
                    "dataset": d, "arm": label, "model": job.model_name if label != "full" or same_model else "reference",
                    "classifier": "logreg",
                    "n_classes": dmeta["n_classes"], "class_names": json.dumps(dmeta["class_names"]),
                    "keep_ratio": meta.get("keep_ratio", 1.0), "prune_layer": meta.get("prune_layer", ""),
                    "embedding_seconds": "", "images_per_second": "", **lin,
                    "method": meta.get("method"), "arm_name": rec["arm"],
                    "mean_patch_tokens": tokens, "gmacs_per_tile": meta.get("gmacs"), "host": args.host,
                })
                if "knn" in rec:
                    knn_rows.append({"dataset": d, "arm": label, **rec["knn"]})
                for shot, m in rec.get("fewshot", {}).items():
                    few_rows.append({"dataset": d, "arm": label, "shots": int(shot), **m})
                if "calibration" in rec:
                    cal_rows.append({"dataset": d, "arm": label, **rec["calibration"]})
            if not (arm == "full" and same_model):
                cmp_rec = json.loads((args.scratch / d / f"{arm}.compare.json").read_text())
                fid_rows.append({"dataset": d, "arm": arm, **cmp_rec.get("fidelity", {})})
                if "bootstrap" in cmp_rec:
                    boot_rows.append({"dataset": d, "arm": arm, "reference": "full", **cmp_rec["bootstrap"]})
        rd = run.result_dir
        _write_csv(rd / "results.csv", rows, RESULT_FIELDS)
        for name, data in (("knn", knn_rows), ("fewshot", few_rows), ("calibration", cal_rows),
                           ("fidelity", fid_rows), ("bootstrap", boot_rows)):
            if data:
                _write_csv(rd / f"{name}.csv", data)
        summary = {
            "output_csv": str(rd / "results.csv"), "result_rows": len(rows), "datasets": datasets, "arm": arm,
            "arm_meta": meta_a, "reference_arm_meta": ref_meta["full"], "embedding_info": arms_json["info"],
            "tasks": args.tasks, "n_boot": args.n_boot, "host": args.host,
            "timing_note": "No timing recorded: GPUs on dune are shared with other users.",
            "note": args.note,
        }
        publish_run_summary(run=run, args=job, summary=summary)
        print(f"[eval] {run.run_key}: {len(rows)} rows -> {rd}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
