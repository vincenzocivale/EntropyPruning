"""Pruning-critical tasks: EAF vs EAGLE / Full on new localised labels (CRC LVI/VI/PNI from TCGA clinical; BRACS atypia/DCIS).

Pre-registered protocol: results_critical_tasks/PROTOCOL.md (sha256 in report). CPU only; existing slide-embedding caches.
Same probe/folds as tcga_wsi_v1 (src.wsi_pipeline.tcga_benchmark). Run with nice -n 19, OMP_NUM_THREADS<=4.
Outputs: $EAF_WSI_ROOT/results/analysis/critical_tasks/
Usage: python scripts/analysis/eaf_critical_tasks.py [--dry-run]
"""
import json, os, re, sys, zipfile, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.wsi_pipeline import tcga_benchmark as tb  # noqa: E402

ROOT = Path(os.environ.get("EAF_WSI_ROOT", "/data2/home/vcivale/data/WSI"))
OUT = ROOT / "results/analysis/critical_tasks"
CLIN = OUT / "gdc_clinical_raw"
CACHE = ROOT / "caches/wsi_eaf"
BRACS_XLSX = ROOT / "datasets/downstream/wsi_level/bracs_v1/histoimage.na.icar.cnr.it/BRACS.xlsx"
SEEDS, NF, NB, MINPAT = [42, 43, 44, 45, 46], 5, 2000, 30
DRY = "--dry-run" in sys.argv
PRIMARY = {"Full": "titan", "EAF": "src01_keep15"}
for k in (25, 100, 400):
    PRIMARY[f"EAGLE_k{k}"] = f"bl__eagle__k{k}_virchow2__none__meanpool"


# ---------------- labels ----------------
def crc_labels():
    pat = {}
    for c in ("coad", "read"):
        d = pd.read_csv(CLIN / f"nationwidechildrens.org_clinical_patient_{c}.txt", sep="\t", skiprows=[1, 2])
        for _, r in d.iterrows():
            pat[r.bcr_patient_barcode] = (f"TCGA-{c.upper()}", r)
    tasks = {}
    for tid, col in (("crc_lvi", "lymphovascular_invasion_indicator"), ("crc_venous_inv", "vascular_invasion_indicator"),
                     ("crc_pni", "perineural_invasion")):
        rows = []
        for coh in ("TCGA-COAD", "TCGA-READ"):
            for f in sorted((CACHE / "tcga_v1/titan" / coh).glob("*.npyd")):
                s = f.name[:-5]; p = s[:12]
                if p not in pat: continue
                v = pat[p][1][col]
                if v in ("YES", "NO"): rows.append((coh, s, p, int(v == "YES")))
        tasks[tid] = ("tcga_v1", rows)
    return tasks


def bracs_labels():
    z = zipfile.ZipFile(BRACS_XLSX)
    ss = [re.sub(r"<[^>]+>", "", s) for s in re.findall(r"<si>(.*?)</si>", z.read("xl/sharedStrings.xml").decode(), re.S)]
    x = z.read("xl/worksheets/sheet1.xml").decode()
    rec = []
    for r in re.findall(r"<row[^>]*>(.*?)</row>", x, re.S)[1:]:
        c = [ss[int(v)] if 't="s"' in a else v for a, v in re.findall(r"<c ([^>]*)>.*?<v>(.*?)</v>", r)]
        if len(c) >= 4: rec.append(c)
    benign = {"N", "PB", "UDH"}
    out = {}
    for tid, pos in (("bracs_atypia", {"FEA", "ADH"}), ("bracs_dcis", {"DCIS"})):
        out[tid] = ("bracs_v1", [("", c[0], f"bracs_p{c[1]}", int(c[3] in pos)) for c in rec if c[3] in pos | benign])
    return out


def arm_dir(key, arm, coh):
    d = CACHE / key / arm
    return d / coh if coh else d


# ---------------- metrics ----------------
def auc_fast(y, s):
    y = np.asarray(y); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = {**crc_labels(), **bracs_labels()}
    elig, preds, aucs, boots = [], [], [], {}
    rng = np.random.default_rng(20261024)
    for tid, (key, rows) in tasks.items():
        arms = dict(PRIMARY)
        if key == "bracs_v1":  # every other cached arm (CAMELYON arm set), descriptive
            for d in sorted((CACHE / key).iterdir()):
                if d.is_dir() and d.name not in arms.values(): arms[d.name] = d.name
        keep = [r for r in rows if all(tb.slide_available(arm_dir(key, PRIMARY[a], r[0]), r[1]) for a in PRIMARY)]
        y = np.array([r[3] for r in keep]); g = np.array([r[2] for r in keep])
        npos, nneg = len(set(g[y == 1])), len(set(g[y == 0]))
        ok = npos >= MINPAT and nneg >= MINPAT
        elig.append(dict(task=tid, n_labelled_slides=len(rows), n_slides=len(keep), pos_slides=int(y.sum()),
                         pos_patients=npos, neg_patients=nneg, included=ok))
        print(tid, elig[-1], flush=True)
        if not ok or DRY: continue
        arms = {a: c for a, c in arms.items() if all(tb.slide_available(arm_dir(key, c, r[0]), r[1]) for r in keep)}
        X = {a: np.stack([tb.load_slide_embedding(arm_dir(key, c, r[0]), r[1]) for r in keep]) for a, c in arms.items()}
        S = {a: [] for a in arms}
        for seed in SEEDS:
            folds = tb.make_group_folds(y, g, n_folds=NF, seed=seed)
            for a in arms:
                sc, fi = tb.cross_validated_scores(X[a], y, folds, seed=seed)
                S[a].append(sc)
                preds.append(pd.DataFrame(dict(task=tid, arm=a, seed=seed, fold=fi, slide_id=[r[1] for r in keep],
                                               patient_id=g, y=y, score=sc)))
        t0 = time.time()
        up = np.unique(g); idx = {p: np.where(g == p)[0] for p in up}
        B = {a: np.empty(NB) for a in arms}
        for b in range(NB):
            ii = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
            for a in arms: B[a][b] = np.nanmean([auc_fast(y[ii], s[ii]) for s in S[a]])
        boots[tid] = B
        for a in arms:
            aucs.append(dict(task=tid, arm=a, cache=arms[a], n=len(y), auroc=np.mean([auc_fast(y, s) for s in S[a]]),
                             lo=np.nanpercentile(B[a], 2.5), hi=np.nanpercentile(B[a], 97.5)))
        print(f"  {tid} done, {len(arms)} arms, bootstrap {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(elig).to_csv(OUT / "eligibility.csv", index=False)
    if DRY: return
    A = pd.DataFrame(aucs); A.to_csv(OUT / "task_arm_auroc.csv", index=False)
    pd.concat(preds).to_csv(OUT / "predictions.csv.gz", index=False)
    pt = A.pivot(index="task", columns="arm", values="auroc")
    dl = []
    for tid, B in boots.items():
        for a, ref in (("EAF", "EAGLE_k25"), ("EAF", "EAGLE_k100"), ("EAF", "EAGLE_k400"), ("EAF", "Full"),
                       ("EAGLE_k25", "Full")):
            d = B[a] - B[ref]
            dl.append(dict(task=tid, contrast=f"{a}-{ref}", delta=pt.loc[tid, a] - pt.loc[tid, ref],
                           lo=np.nanpercentile(d, 2.5), hi=np.nanpercentile(d, 97.5), p_le0=float(np.mean(d <= 0))))
    D = pd.DataFrame(dl); D.to_csv(OUT / "task_deltas.csv", index=False)
    hs = []
    for a, ref in (("EAF", "EAGLE_k25"), ("EAF", "Full"), ("EAF", "EAGLE_k100"), ("EAF", "EAGLE_k400")):
        m = np.mean([B[a] - B[ref] for B in boots.values()], 0)
        pts = [pt.loc[t, a] - pt.loc[t, ref] for t in boots]
        hs.append(dict(contrast=f"{a}-{ref}", n_tasks=len(pts), mean_delta=np.mean(pts), lo=np.percentile(m, 2.5),
                       hi=np.percentile(m, 97.5), n_positive=int(np.sum(np.array(pts) > 0))))
    H = pd.DataFrame(hs); H.to_csv(OUT / "hypothesis_summary.csv", index=False)
    print(H.to_string()); print(D[D.contrast.isin(["EAF-EAGLE_k25", "EAF-Full"])].to_string())
    json.dump(dict(script=__file__, seeds=SEEDS, n_bootstrap=NB, min_patients=MINPAT, arms_primary=PRIMARY,
                   utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), open(OUT / "run_provenance.json", "w"), indent=2)
    # figure: per-task delta forest
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    sub = D[D.contrast.isin(["EAF-EAGLE_k25", "EAF-Full"])].reset_index(drop=True)
    for i, (c, col) in enumerate((("EAF-EAGLE_k25", "#2a6fbb"), ("EAF-Full", "#999999"))):
        s = sub[sub.contrast == c]; yy = np.arange(len(s)) + (0.15 if i == 0 else -0.15)
        ax.errorbar(s.delta, yy, xerr=[s.delta - s.lo, s.hi - s.delta], fmt="o", color=col, label=c.replace("-", " − "), capsize=2)
    ax.set_yticks(np.arange(len(s))); ax.set_yticklabels(s.task); ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Δ AUROC (patient bootstrap 95% CI)"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fig_critical_task_deltas.png", dpi=200)


if __name__ == "__main__":
    main()
