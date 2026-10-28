"""Heng et al. 2017 (J Pathol, Table S2) TCGA-BRCA pathologist morphology labels: EAF vs EAGLE vs Full.

Pre-registered protocol: EAF_paper/results_critical_tasks/PROTOCOL_HENG2017.md (sha256 in heng2017/report.md).
Same probe / folds / bootstrap as scripts/analysis/eaf_critical_tasks.py. CPU only, existing tcga_v1 caches.
Input: $OUT/heng2017_tblS2_labels.csv (cols A,C-N,P,U of Sheet1, parsed from the xlsx via zipfile; xlsx sha256 checked by driver).
Run: OMP_NUM_THREADS=4 nice -n 19 python scripts/analysis/eaf_heng2017_tasks.py [--dry-run]
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.wsi_pipeline import tcga_benchmark as tb  # noqa: E402

ROOT = Path(os.environ.get("EAF_WSI_ROOT", "/data2/home/vcivale/data/WSI"))
OUT = ROOT / "results/analysis/critical_tasks/heng2017"
CACHE = ROOT / "caches/wsi_eaf/tcga_v1"
COH = "TCGA-BRCA"
SEEDS, NF, NB, MINPAT = [42, 43, 44, 45, 46], 5, 2000, 30
DRY = "--dry-run" in sys.argv
PRIMARY = {"Full": "titan", "EAF": "src01_keep15"}
for k in (25, 100, 400):
    PRIMARY[f"EAGLE_k{k}"] = f"bl__eagle__k{k}_virchow2__none__meanpool"
EXTRA = {f"EAGLE_k{k}_v2eafTile": f"bl__eagle__k{k}_virchow2eaf__tile__meanpool" for k in (25, 100, 400)}
CRIT = ["mitosis_3v1", "lvi", "lcis", "dcis", "necrosis", "fibrotic_focus"]
DIFF = ["pam50_prolif_tert", "pleomorphism_3v12", "tubule_3v12", "inflammation"]


def auc_fast(y, s):
    y = np.asarray(y); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def num(v):
    try: return float(v)
    except (TypeError, ValueError): return np.nan


def build():
    L = pd.read_csv(OUT / "heng2017_tblS2_labels.csv", dtype=str).set_index("Sample")
    slides = sorted(f.name[:-5] for f in (CACHE / "titan" / COH).glob("*.npyd"))
    slides = [s for s in slides if "-DX" in s and all(tb.slide_available(CACHE / c / COH, s) for c in PRIMARY.values())]
    bypat = {}
    for s in slides: bypat.setdefault(s[:12], []).append(s)
    pats = [p for p in L.index if p in bypat]
    match = dict(labelled_patients=len(L), matched_patients=len(pats), match_rate=len(pats) / len(L),
                 brca_dx_slides_all_arms=len(slides), matched_slides=sum(len(bypat[p]) for p in pats))
    col = lambda c: {p: num(L.loc[p, c]) for p in pats}
    def binary(c, fn):
        v = col(c); return {p: fn(x) for p, x in v.items() if not np.isnan(x) and fn(x) is not None}
    lab = {
        "mitosis_3v1": binary("Mitosis", lambda x: {3: 1, 1: 0}.get(int(x))),
        "lvi": binary("Lymphovascular Invasion", lambda x: int(x)),
        "lcis": binary("LCIS", lambda x: int(x)),
        "dcis": binary("DCIS", lambda x: int(x)),
        "necrosis": binary("Necrosis", lambda x: int(x)),
        "fibrotic_focus": binary("Fibrotic Focus", lambda x: int(x)),
        "pleomorphism_3v12": binary("Nuclear Pleomorphism", lambda x: int(x == 3)),
        "tubule_3v12": binary("Epithelial Tubule", lambda x: int(x == 3)),
        "inflammation": binary("Inflammation", lambda x: int(x)),
    }
    pr = {p: x for p, x in col("Proliferation").items() if not np.isnan(x)}
    t1, t2 = np.quantile(list(pr.values()), [1 / 3, 2 / 3])
    lab["pam50_prolif_tert"] = {p: (1 if x > t2 else 0) for p, x in pr.items() if x > t2 or x <= t1}
    # secondary ordinal/continuous (descriptive): probe trained on binary target, Spearman of OOF score vs value
    sec = {"mitosis_ord": (binary("Mitosis", lambda x: int(x == 3)), col("Mitosis")),
           "pam50_prolif_cont": ({p: int(x > t2) for p, x in pr.items()}, pr)}
    rows = lambda d: [(s, p, int(y)) for p, y in d.items() for s in bypat[p]]
    return {t: rows(d) for t, d in lab.items()}, {t: (rows(d), v) for t, (d, v) in sec.items()}, match


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks, sec, match = build()
    print(match, flush=True)
    arms = {**PRIMARY, **{a: c for a, c in EXTRA.items() if (CACHE / c / COH).is_dir()}}
    elig, aucs, preds, boots, secr = [], [], [], {}, []
    rng = np.random.default_rng(20261024)
    emb = {}
    def X(a, keep):
        return np.stack([emb.setdefault((a, r[0]), tb.load_slide_embedding(CACHE / arms[a] / COH, r[0])) for r in keep])
    for tid, rows in tasks.items():
        y = np.array([r[2] for r in rows]); g = np.array([r[1] for r in rows])
        npos, nneg = len(set(g[y == 1])), len(set(g[y == 0]))
        ok = npos >= MINPAT and nneg >= MINPAT
        elig.append(dict(task=tid, cls="critical" if tid in CRIT else "diffuse", n_slides=len(rows), pos_slides=int(y.sum()),
                         pos_patients=npos, neg_patients=nneg, included=ok))
        print(elig[-1], flush=True)
        if not ok or DRY: continue
        ar = [a for a in arms if all(tb.slide_available(CACHE / arms[a] / COH, r[0]) for r in rows)]
        S = {a: [] for a in ar}
        for seed in SEEDS:
            folds = tb.make_group_folds(y, g, n_folds=NF, seed=seed)
            for a in ar:
                sc, fi = tb.cross_validated_scores(X(a, rows), y, folds, seed=seed)
                S[a].append(sc)
                preds.append(pd.DataFrame(dict(task=tid, arm=a, seed=seed, fold=fi, slide_id=[r[0] for r in rows],
                                               patient_id=g, y=y, score=sc)))
        up = np.unique(g); idx = {p: np.where(g == p)[0] for p in up}
        B = {a: np.empty(NB) for a in ar}
        for b in range(NB):
            ii = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
            for a in ar: B[a][b] = np.nanmean([auc_fast(y[ii], s[ii]) for s in S[a]])
        boots[tid] = B
        for a in ar:
            aucs.append(dict(task=tid, arm=a, cache=arms[a], n=len(y), auroc=np.mean([auc_fast(y, s) for s in S[a]]),
                             lo=np.nanpercentile(B[a], 2.5), hi=np.nanpercentile(B[a], 97.5)))
        print(f"  {tid} done", flush=True)
    pd.DataFrame(elig).to_csv(OUT / "eligibility.csv", index=False)
    json.dump(match, open(OUT / "match_rate.json", "w"), indent=2)
    if DRY: return
    for tid, (rows, val) in sec.items():  # descriptive secondaries
        y = np.array([r[2] for r in rows]); g = np.array([r[1] for r in rows]); v = np.array([val[r[1]] for r in rows])
        for a in arms:
            rho = []
            for seed in SEEDS:
                sc, _ = tb.cross_validated_scores(X(a, rows), y, tb.make_group_folds(y, g, n_folds=NF, seed=seed), seed=seed)
                rho.append(spearmanr(sc, v).correlation)
            secr.append(dict(task=tid, arm=a, n=len(y), spearman=np.mean(rho)))
    pd.DataFrame(secr).to_csv(OUT / "secondary_spearman.csv", index=False)
    A = pd.DataFrame(aucs); A.to_csv(OUT / "task_arm_auroc.csv", index=False)
    pd.concat(preds).to_csv(OUT / "predictions.csv.gz", index=False)
    pt = A.pivot(index="task", columns="arm", values="auroc")
    dl = []
    for tid, B in boots.items():
        for a, ref in (("EAF", "EAGLE_k25"), ("EAF", "EAGLE_k100"), ("EAF", "EAGLE_k400"), ("EAF", "Full"), ("EAGLE_k25", "Full")):
            d = B[a] - B[ref]
            dl.append(dict(task=tid, cls="critical" if tid in CRIT else "diffuse", contrast=f"{a}-{ref}",
                           delta=pt.loc[tid, a] - pt.loc[tid, ref], lo=np.nanpercentile(d, 2.5),
                           hi=np.nanpercentile(d, 97.5), p_le0=float(np.mean(d <= 0))))
    D = pd.DataFrame(dl); D.to_csv(OUT / "task_deltas.csv", index=False)
    hs = []
    crit = [t for t in CRIT if t in boots]; diff = [t for t in DIFF if t in boots]
    def mean_rep(ts, a, ref): return np.mean([boots[t][a] - boots[t][ref] for t in ts], 0)
    def mean_pt(ts, a, ref): return [pt.loc[t, a] - pt.loc[t, ref] for t in ts]
    for a, ref in (("EAF", "EAGLE_k25"), ("EAF", "Full"), ("EAF", "EAGLE_k100"), ("EAF", "EAGLE_k400")):
        for nm, ts in (("critical", crit), ("diffuse", diff)):
            m = mean_rep(ts, a, ref); p = mean_pt(ts, a, ref)
            hs.append(dict(contrast=f"{a}-{ref}", set=nm, n_tasks=len(ts), mean_delta=np.mean(p), lo=np.percentile(m, 2.5),
                           hi=np.percentile(m, 97.5), n_positive=int(np.sum(np.array(p) > 0))))
        m = mean_rep(crit, a, ref) - mean_rep(diff, a, ref)
        hs.append(dict(contrast=f"{a}-{ref}", set="critical_minus_diffuse", n_tasks=len(crit) + len(diff),
                       mean_delta=np.mean(mean_pt(crit, a, ref)) - np.mean(mean_pt(diff, a, ref)),
                       lo=np.percentile(m, 2.5), hi=np.percentile(m, 97.5), n_positive=np.nan))
    H = pd.DataFrame(hs); H.to_csv(OUT / "hypothesis_summary.csv", index=False)
    print(H.to_string()); print(D[D.contrast.isin(["EAF-EAGLE_k25", "EAF-Full"])].to_string())
    print(pd.DataFrame(secr).to_string())
    json.dump(dict(script=__file__, seeds=SEEDS, n_bootstrap=NB, min_patients=MINPAT, arms=arms, match=match,
                   utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), open(OUT / "run_provenance.json", "w"), indent=2)


if __name__ == "__main__":
    main()
