"""CPTAC-PDA LVI (T1, primary) and CPTAC-CCRCC grade G3-4 vs G1-2 (T2, secondary): EAF vs EAGLE vs Full.

Protocol: EAF_paper/results_critical_tasks/PROTOCOL_CPTAC.md (sha256 in cptac/report.md). Same probe/folds/bootstrap as
eaf_heng2017_tasks.py. CPU only, existing cptac_v1_ext caches. Input: $OUT/full3.json (GDC dump, sha256 checked).
Run: OMP_NUM_THREADS=4 nice -n 19 python scripts/analysis/eaf_cptac_tasks.py [--dry-run]
"""
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.wsi_pipeline import tcga_benchmark as tb  # noqa: E402

ROOT = Path(os.environ.get("EAF_WSI_ROOT", "/data2/home/vcivale/data/WSI"))
OUT = ROOT / "results/analysis/critical_tasks/cptac"
CACHE = ROOT / "caches/wsi_eaf/cptac_v1_ext"
SPL = ROOT / "datasets/downstream/wsi_level/pathobench_v1/splits"
GDC_SHA = "c4e34cd02997240528579b56fcf94c385201e6c367448c1c9d2c36758c533b58"
SEEDS, NF, NB, MINPAT = [42, 43, 44, 45, 46], 5, 2000, 30
DRY = "--dry-run" in sys.argv
PRIMARY = {"Full": "titan", "EAF": "src01_keep15"}
for k in (25, 100, 400):
    PRIMARY[f"EAGLE_k{k}"] = f"bl__eagle__k{k}_virchow2__none__meanpool"
EXTRA = {f"EAGLE_k{k}_v2eafTile": f"bl__eagle__k{k}_virchow2eaf__tile__meanpool" for k in (25, 100, 400)}
TASKS = {"pda_lvi": "cptac_pda", "ccrcc_grade_g34_vs_g12": "cptac_ccrcc"}


def auc_fast(y, s):
    y = np.asarray(y); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def gdc_labels():
    raw = (OUT / "full3.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == GDC_SHA, "full3.json sha256 mismatch"
    lvi, grade = {}, {}
    for h in json.loads(raw)["data"]["hits"]:
        cid = h["submitter_id"]; lv, gr = set(), set()
        for d in h.get("diagnoses") or []:
            g = d.get("tumor_grade")
            if g in ("G1", "G2"): gr.add(0)
            elif g in ("G3", "G4"): gr.add(1)
            for p in d.get("pathology_details") or []:
                v = p.get("lymphatic_invasion_present")
                if v == "Yes": lv.add(1)
                elif v == "No": lv.add(0)
        if len(lv) == 1: lvi[cid] = lv.pop()
        if len(gr) == 1: grade[cid] = gr.pop()
    return {"pda_lvi": lvi, "ccrcc_grade_g34_vs_g12": grade}


def build():
    lab = gdc_labels()
    slides = sorted(f.name[:-5] for f in (CACHE / "titan").glob("*.npyd"))
    slides = [s for s in slides if all(tb.slide_available(CACHE / c, s) for c in PRIMARY.values())]
    tasks, match = {}, {}
    for t, sp in TASKS.items():
        pats = sorted(set().union(*[set(pd.read_csv(f, sep="\t", usecols=["case_id"]).case_id) for f in (SPL / sp).glob("*/k=all.tsv")]))
        bypat = {p: [s for s in slides if s.startswith(p + "-")] for p in pats}
        lp = [p for p in pats if p in lab[t] and bypat[p]]
        match[t] = dict(cohort_patients=len(pats), with_slides=sum(bool(v) for v in bypat.values()),
                        labelled_with_slides=len(lp), unlabelled_excluded=sum(bool(bypat[p]) and p not in lab[t] for p in pats))
        tasks[t] = [(s, p, int(lab[t][p])) for p in lp for s in bypat[p]]
    return tasks, match


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks, match = build()
    print(match, flush=True)
    arms = {**PRIMARY, **{a: c for a, c in EXTRA.items() if (CACHE / c).is_dir()}}
    elig, aucs, preds, boots = [], [], [], {}
    rng = np.random.default_rng(20261024)
    emb = {}
    def X(a, keep):
        return np.stack([emb.setdefault((a, r[0]), tb.load_slide_embedding(CACHE / arms[a], r[0])) for r in keep])
    for tid, rows in tasks.items():
        y = np.array([r[2] for r in rows]); g = np.array([r[1] for r in rows])
        npos, nneg = len(set(g[y == 1])), len(set(g[y == 0]))
        ok = npos >= MINPAT and nneg >= MINPAT
        elig.append(dict(task=tid, n_slides=len(rows), pos_slides=int(y.sum()), pos_patients=npos, neg_patients=nneg, included=ok))
        print(elig[-1], flush=True)
        if not ok or DRY: continue
        ar = [a for a in arms if all(tb.slide_available(CACHE / arms[a], r[0]) for r in rows)]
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
    D = pd.DataFrame(dl); D.to_csv(OUT / "task_deltas.csv", index=False)
    print(A.to_string()); print(D.to_string())
    json.dump(dict(script=__file__, seeds=SEEDS, n_bootstrap=NB, min_patients=MINPAT, arms=arms, match=match,
                   utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), open(OUT / "run_provenance.json", "w"), indent=2)


if __name__ == "__main__":
    main()
