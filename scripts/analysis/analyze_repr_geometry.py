#!/usr/bin/env python
"""CPU-only global preservation + local topology of Full <-> EAF slide embeddings (see src/wsi_pipeline/repr_geometry.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.wsi_pipeline.cpu_only import enforce_cpu_only  # noqa: E402

enforce_cpu_only()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import numpy as np  # noqa: E402

from scripts.analysis.audit_repr_embeddings import run_audit  # noqa: E402
from src.wsi_pipeline import repr_geometry as rg  # noqa: E402
from src.wsi_pipeline.repr_analysis_io import load_paired_embeddings  # noqa: E402

SEED = 20260930


def analyze_scope(pe, idx, case_ids, scope, n_rep, seed):
    key = pe.dataset_key
    F, E_ = pe.full[idx].astype(np.float64), pe.eaf[idx].astype(np.float64)
    sid = [pe.slide_ids[i] for i in idx]
    nt = pe.n_tiles[idx]
    n = len(idx)
    W = rg.case_bootstrap_weights(case_ids, n_rep, seed)
    unit = "cases" if len(set(case_ids)) < n else "slides(=cases)"
    cos, cosc = rg.paired_cosine(F, E_), rg.paired_cosine(F, E_, centre=True)
    dF, dE = rg.pairwise_distances(F), rg.pairwise_distances(E_)
    cF, cE = rg.pairwise_distances(F, "cosine"), rg.pairwise_distances(E_, "cosine")
    cka = rg.linear_cka(F, E_)
    dc = rg.distance_correlations(dF, dE, seed)
    dcc = rg.distance_correlations(cF, cE, seed)
    ds = rg.distortion_summary(dF, dE)
    dsc = rg.distortion_summary(cF, cE)
    # bootstrap of dataset-level global metrics
    pear, dist_norm = rg.bootstrap_pair_stats(dF, dE, ds["scale_s"], W)
    cka_reps = np.array([rg.linear_cka(F, E_, w) for w in W])
    _, dist_raw = rg.bootstrap_pair_stats(dF, dE, 1.0, W)
    row = dict(dataset=key, scope=scope, n_slides=n, n_cases=len(set(case_ids)), bootstrap_unit=unit, n_boot=n_rep, boot_seed=seed,
               n_tiles_unknown=int((nt < 0).sum()))
    for name, v in (("cosine", cos), ("cosine_centred", cosc), ("mean_rel_distortion_norm", ds["_per_slide_norm"]),
                    ("mean_rel_distortion_raw", ds["_per_slide_raw"])):
        s = rg.summarize(v)
        lo, hi = rg.ci_of_weighted_mean(v, W)
        row.update({f"{name}_mean": s["mean"], f"{name}_ci_lo": lo, f"{name}_ci_hi": hi, f"{name}_median": s["median"],
                    f"{name}_q05": s["q05"], f"{name}_q25": s["q25"], f"{name}_q75": s["q75"], f"{name}_q95": s["q95"]})
    row.update(linear_cka=cka, linear_cka_ci_lo=rg.pctl_ci(cka_reps)[0], linear_cka_ci_hi=rg.pctl_ci(cka_reps)[1],
               eucl_dist_pearson=dc["pearson"], eucl_dist_pearson_ci_lo=rg.pctl_ci(pear)[0], eucl_dist_pearson_ci_hi=rg.pctl_ci(pear)[1],
               eucl_dist_spearman=dc["spearman"], dist_pair_mode=dc["pair_mode"], n_pairs=dc["n_pairs"],
               cosdist_pearson=dcc["pearson"], cosdist_spearman=dcc["spearman"],
               eucl_scale_s=ds["scale_s"], eucl_rel_distortion_norm_mean=ds["rel_distortion_norm_mean"],
               eucl_rel_distortion_norm_mean_ci_lo=rg.pctl_ci(dist_norm)[0], eucl_rel_distortion_norm_mean_ci_hi=rg.pctl_ci(dist_norm)[1],
               eucl_rel_distortion_norm_median=ds["rel_distortion_norm_median"],
               eucl_rel_distortion_raw_mean=ds["rel_distortion_raw_mean"],
               eucl_rel_distortion_raw_mean_ci_lo=rg.pctl_ci(dist_raw)[0], eucl_rel_distortion_raw_mean_ci_hi=rg.pctl_ci(dist_raw)[1],
               eucl_rel_distortion_raw_median=ds["rel_distortion_raw_median"],
               cosdist_scale_s=dsc["scale_s"], cosdist_rel_distortion_norm_mean=dsc["rel_distortion_norm_mean"],
               cosdist_rel_distortion_norm_median=dsc["rel_distortion_norm_median"],
               cosdist_rel_distortion_raw_mean=dsc["rel_distortion_raw_mean"], cosdist_rel_distortion_raw_median=dsc["rel_distortion_raw_median"])
    per_slide = [dict(slide_id=sid[i], dataset=key, scope=scope, n_tiles=int(nt[i]), cosine=float(cos[i]), cosine_centred=float(cosc[i]),
                      mean_rel_distortion=float(ds["_per_slide_norm"][i]), mean_rel_distortion_raw=float(ds["_per_slide_raw"][i])) for i in range(n)]
    # local topology
    knn = [dict(slide_id=sid[i], dataset=key, scope=scope, n_tiles=int(nt[i])) for i in range(n)]
    topo = []
    for space, metric in (("euclidean", "euclidean"), ("cosine", "cosine")):
        pre = "" if space == "euclidean" else "cos_"
        for k in rg.KS:
            jac, ov = rg.knn_retention(rg.knn_indices(F, k, metric), rg.knn_indices(E_, k, metric))
            ch = rg.chance_knn(n, k)
            for i in range(n):
                knn[i][f"{pre}jaccard_k{k}"], knn[i][f"{pre}overlap_k{k}"] = float(jac[i]), float(ov[i])
            for mname, v in (("jaccard", jac), ("overlap", ov)):
                s = rg.summarize(v)
                lo, hi = rg.ci_of_weighted_mean(v, W)
                topo.append(dict(dataset=key, scope=scope, k=k, metric_space=space, metric=mname, **s, mean_ci_lo=lo, mean_ci_hi=hi,
                                 chance_level=ch[mname], bootstrap_unit=unit, n_boot=n_rep))
    return row, per_slide, knn, topo


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out-base", default=None)
    a = ap.parse_args(argv)
    root = Path(os.environ["EAF_WSI_ROOT"])
    base = Path(a.out_base) if a.out_base else root / "results/analysis/representation_geometry"
    out = base / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    cache_dirs = [root / "caches/wsi_eaf" / k / sub for k in rg.DATASETS for sub in ("titan", "src01_keep15")]
    fp_before = rg.fingerprint_dirs(cache_dirs)
    try:
        loaded = {k: load_paired_embeddings(k, root) for k in rg.DATASETS}
        audit = run_audit(root, out, loaded)
        glob, ps, pk, lt = [], [], [], []
        for key, sd in rg.DATASETS.items():
            pe = loaded[key]
            splits = rg.read_panel_splits(root, sd)
            for scope in ("panel_splits", "all_cached"):
                idx = [i for i, s in enumerate(pe.slide_ids) if scope == "all_cached" or s in splits]
                cases = [splits.get(pe.slide_ids[i], pe.slide_ids[i]) for i in idx]   # unsplit slide = its own case
                t1 = time.time()
                r, p, k_, t = analyze_scope(pe, idx, cases, scope, a.n_boot, SEED)
                print(key, scope, len(idx), f"{time.time() - t1:.1f}s", flush=True)
                glob.append(r); ps += p; pk += k_; lt += t
        rg.write_csv_exclusive(out / "global_preservation.csv", glob)
        rg.write_csv_exclusive(out / "per_slide_global.csv", ps)
        rg.write_csv_exclusive(out / "per_slide_knn.csv", pk)
        rg.write_csv_exclusive(out / "local_topology.csv", lt)
        import scipy
        try:
            sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parents[2]).stdout.strip()
        except Exception:
            sha = None
        with open(out / "run_provenance.json", "x") as f:
            json.dump(dict(git_sha=sha, numpy=np.__version__, scipy=scipy.__version__, python=sys.version, seed=SEED,
                           config=dict(n_boot=a.n_boot, ks=list(rg.KS), all_pairs_max_n=rg.ALL_PAIRS_MAX_N, pair_sample_size=rg.PAIR_SAMPLE_SIZE,
                                       datasets=rg.DATASETS, bootstrap="case-level, percentile 95% CI; per-slide metrics fixed, mean re-weighted; "
                                       "CKA/pearson/mean-distortion recomputed per replicate with slide weights; distortion scale s fixed at full-sample value; "
                                       "Spearman and medians have no CI"), omp_num_threads=os.environ.get("OMP_NUM_THREADS")), f, indent=2)
        fp_after = rg.fingerprint_dirs(cache_dirs)
        with open(out / "RUN_COMPLETE.json", "x") as f:
            json.dump(dict(status="complete", completed_utc=datetime.now(timezone.utc).isoformat(), cpu_only=True, gpu_used=False,
                           source_caches_unchanged=fp_before == fp_after, cache_listing_sha256_before=fp_before, cache_listing_sha256_after=fp_after,
                           runtime_s=time.time() - t0, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                           torch_imported="torch" in sys.modules), f, indent=2)
        print(out)
    except BaseException as e:
        with open(out / "RUN_ABORTED.json", "x") as f:
            json.dump(dict(status="aborted", error=repr(e), traceback=traceback.format_exc(), cpu_only=True, gpu_used=False), f, indent=2)
        raise


if __name__ == "__main__":
    main()
