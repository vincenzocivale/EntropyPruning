"""TCGA LUAD/LUSC/STAD lymphovascular invasion from pathology-report text (TCGA-Reports, frozen extractor v2): EAF vs EAGLE vs Full.

Protocol: EAF_paper/results_critical_tasks/PROTOCOL_TCGA_REPORTS.md (+ addenda). Labels: $OUT/tcga_report_lvi_labels_v2.csv (sha256 checked),
produced by lvi_extractor_v2.py before any embedding was read. Same probe/folds/bootstrap as eaf_heng2017_tasks.py. CPU only, tcga_v1 caches.
Run: OMP_NUM_THREADS=4 nice -n 19 python scripts/analysis/eaf_tcga_report_lvi.py [--dry-run]
"""
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.wsi_pipeline import tcga_benchmark as tb  # noqa: E402

ROOT = Path(os.environ.get("EAF_WSI_ROOT", "/data2/home/vcivale/data/WSI"))
OUT = ROOT / "results/analysis/critical_tasks/tcga_reports"
CACHE = ROOT / "caches/wsi_eaf/tcga_v1"
LAB_SHA = "00cf60cf92b0757ace1a4399b1d8b8b689ded25b580376049da6668c54435a7b"
SEEDS, NF, NB, MINPAT = [42, 43, 44, 45, 46], 5, 2000, 30
DRY = "--dry-run" in sys.argv
PRIMARY = {"Full": "titan", "EAF": "src01_keep15"}
for k in (25, 100, 400):
    PRIMARY[f"EAGLE_k{k}"] = f"bl__eagle__k{k}_virchow2__none__meanpool"
EXTRA = {f"EAGLE_k{k}_v2eafTile": f"bl__eagle__k{k}_virchow2eaf__tile__meanpool" for k in (25, 100, 400)}
COHORTS = ["LUAD", "LUSC", "STAD"]


def auc_fast(y, s):
    y = np.asarray(y); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def build():
    f = OUT / "tcga_report_lvi_labels_v2.csv"
    assert hashlib.sha256(f.read_bytes()).hexdigest() == LAB_SHA, "label csv sha256 mismatch"
    L = pd.read_csv(f, dtype={"label": "Int64"}).dropna(subset=["label"])
    tasks, match = {}, {}
    for c in COHORTS:
        coh = f"TCGA-{c}"
        slides = sorted(x.name[:-5] for x in (CACHE / "titan" / coh).glob("*.npyd"))
        slides = [s for s in slides if "-DX" in s and all(tb.slide_available(CACHE / a / coh, s) for a in PRIMARY.values())]
        bypat = {}
        for s in slides: bypat.setdefault(s[:12], []).append(s)
        Lc = L[L.cohort == c]
        pats = [p for p in Lc.patient if p in bypat]
        match[c] = dict(labelled_patients=len(Lc), matched_patients=len(pats), dx_slides_all_arms=len(slides),
                        matched_slides=sum(len(bypat[p]) for p in pats))
        lab = dict(zip(Lc.patient, Lc.label))
        tasks[c] = [(s, p, int(lab[p])) for p in pats for s in bypat[p]]
    return tasks, match


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks, match = build()
    print(match, flush=True)
    elig, aucs, preds, boots = [], [], [], {}
    rng = np.random.default_rng(20261024)
    emb = {}
    for c, rows in tasks.items():
        coh = f"TCGA-{c}"
        arms = {**PRIMARY, **{a: x for a, x in EXTRA.items() if (CACHE / x / coh).is_dir()}}
        X = lambda a, keep: np.stack([emb.setdefault((a, r[0]), tb.load_slide_embedding(CACHE / arms[a] / coh, r[0])) for r in keep])
        tid = f"{c.lower()}_lvi_report"
        y = np.array([r[2] for r in rows]); g = np.array([r[1] for r in rows])
        npos, nneg = len(set(g[y == 1])), len(set(g[y == 0]))
        ok = npos >= MINPAT and nneg >= MINPAT
        elig.append(dict(task=tid, n_slides=len(rows), pos_slides=int(y.sum()), pos_patients=npos, neg_patients=nneg, included=ok))
        print(elig[-1], flush=True)
        if not ok or DRY: continue
        ar = [a for a in arms if all(tb.slide_available(CACHE / arms[a] / coh, r[0]) for r in rows)]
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
    A = pd.DataFrame(aucs); A.to_csv(OUT / "task_arm_auroc.csv", index=False)
    pd.concat(preds).to_csv(OUT / "predictions.csv.gz", index=False)
    pt = A.pivot(index="task", columns="arm", values="auroc")
    dl = []
    for tid, B in boots.items():
        for a, ref in (("EAF", "EAGLE_k25"), ("EAF", "EAGLE_k100"), ("EAF", "EAGLE_k400"), ("EAF", "Full"), ("EAGLE_k25", "Full")):
            d = B[a] - B[ref]
            dl.append(dict(task=tid, contrast=f"{a}-{ref}", delta=pt.loc[tid, a] - pt.loc[tid, ref],
                           lo=np.nanpercentile(d, 2.5), hi=np.nanpercentile(d, 97.5), p_le0=float(np.mean(d <= 0))))
    ts = list(boots)
    for a, ref in (("EAF", "EAGLE_k25"), ("EAF", "Full")):  # task-mean over included tasks (independent patients across cohorts)
        m = np.mean([boots[t][a] - boots[t][ref] for t in ts], 0)
        dl.append(dict(task="mean_included", contrast=f"{a}-{ref}", delta=np.mean([pt.loc[t, a] - pt.loc[t, ref] for t in ts]),
                       lo=np.percentile(m, 2.5), hi=np.percentile(m, 97.5), p_le0=float(np.mean(m <= 0))))
    D = pd.DataFrame(dl); D.to_csv(OUT / "task_deltas.csv", index=False)
    print(A.to_string()); print(D.to_string())
    json.dump(dict(script=__file__, seeds=SEEDS, n_bootstrap=NB, min_patients=MINPAT, match=match,
                   utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), open(OUT / "run_provenance.json", "w"), indent=2)


if __name__ == "__main__":
    main()
