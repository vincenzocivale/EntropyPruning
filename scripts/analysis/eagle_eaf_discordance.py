"""Per-slide / per-patient discordance analysis: EAF vs EAGLE (and vs Full).

Roadmap item 3.3. CPU-only, analysis-only; reads existing predictions.csv files.

Inputs (read-only):
  $EAF_WSI_ROOT/results/wsi_evaluation/{tcga_classification,tcga_cptac_external,tcga_survival}/.../predictions.csv
  Arm identity is resolved from each run's run_provenance.json `cache_roots`.
  Tile counts from the Full TITAN cache h5 `coords` (number of tissue tiles).
Outputs:
  $EAF_WSI_ROOT/results/analysis/eagle_eaf_discordance/*.csv, report.md, *.png

Conventions:
  * Classification: per slide, y_score averaged over the 5 seeds (seed ensemble; each seed
    is a CV out-of-fold prediction).  External CPTAC: mlp `ensemble` rows, averaged over seeds.
  * Hard labels: prevalence-matched threshold per (task, arm): the top-q fraction of scores is
    called positive with q = observed prevalence.  This avoids 0.5 thresholds on imbalanced,
    uncalibrated MLP outputs and treats every arm identically (label-free except prevalence).
  * Survival: per-patient "pairwise concordance" = fraction of comparable pairs (within
    cohort/endpoint/seed/fold, Harrell rules) involving that patient that are correctly ordered;
    averaged over seeds.  A patient is "won" by an arm if its concordance is >0.1 higher.
  * Bootstrap: patient-clustered (resample patients), 1000 reps, single process.
"""
import glob, json, os, re, sys
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("EAF_WSI_ROOT", "/data2/home/vcivale/data/WSI")
RES = f"{ROOT}/results/wsi_evaluation"
CACHE = "/data2/home/vcivale/projects/imaging/data/WSI/caches/wsi_eaf"
OUT = f"{ROOT}/results/analysis/eagle_eaf_discordance"
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(0)
NBOOT = 1000

def arm_name(path):
    s = path.rstrip("/").split("/")[-2] if path.endswith("/") else path.split("/")
    p = path.split("/caches/wsi_eaf/")[-1].split("/")
    a = p[1]
    return {"src01_keep15": "EAF", "titan": "Full"}.get(a, a)

def short(a):
    m = re.match(r"bl__eagle__k(\d+)_virchow2(eaf)?__(none|tile)__meanpool", a)
    if not m: return a
    return f"EAGLE{'+EAF' if m.group(2) else ''}_k{m.group(1)}"

def load_runs(bench, keycols, scorecol):
    arms = {}
    for d in sorted(glob.glob(f"{RES}/{bench}/*/*/")):
        try: p = json.load(open(d + "run_provenance.json"))
        except Exception: continue
        cr = p.get("cache_roots", {})
        df = pd.read_csv(d + "predictions.csv")
        for rep, v in cr.items():
            v0 = list(v.values())[0] if isinstance(v, dict) else v
            a = short(arm_name(v0))
            if a in arms: continue  # first (oldest) run wins; Full identical across runs
            arms[a] = df[df.representation == rep].copy()
    return arms

# ---------------- tile counts ----------------
_tc = {}
def tile_count(dataset, cohort, slide):
    k = (cohort, slide)
    if k in _tc: return _tc[k]
    import h5py
    n = np.nan
    for f in glob.glob(f"{CACHE}/{dataset}/titan/{cohort}/{slide}.h5"):
        try:
            with h5py.File(f, "r") as h: n = h["coords"].shape[0]
        except Exception: pass
    _tc[k] = n
    return n

def mcnemar_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5))

def hard(s, y):
    q = y.mean()
    thr = np.quantile(s, 1 - q)
    return (s >= thr).astype(int)

def boot_ci(pid, vals, fn=np.mean):
    up = np.unique(pid); idx = {p: np.where(pid == p)[0] for p in up}
    out = []
    for _ in range(NBOOT):
        sel = np.concatenate([idx[p] for p in RNG.choice(up, len(up))])
        out.append(fn(vals[sel]))
    return np.percentile(out, [2.5, 97.5])

# ---------------- classification ----------------
def classif(bench, arms, task_col, extra_filter=None, dataset="tcga_v1"):
    per = {}
    for a, df in arms.items():
        if extra_filter is not None: df = extra_filter(df)
        g = df.groupby([task_col, "slide_id"]).agg(patient_id=("patient_id", "first"), y_true=("y_true", "first"),
                                                     y_score=("y_score", "mean"), cohort=("cohort", "first") if "cohort" in df else ("patient_id", "first")).reset_index()
        per[a] = g
    return per

def compare_cls(per, ref, others, bench, dataset):
    rows, slides = [], []
    for task in sorted(per[ref][per[ref].columns[0]].unique()):
        tcol = per[ref].columns[0]
        R = per[ref][per[ref][tcol] == task].set_index("slide_id")
        R["pred"] = hard(R.y_score.values, R.y_true.values)
        for o in others:
            if o not in per: continue
            O = per[o][per[o][tcol] == task].set_index("slide_id")
            j = R.join(O[["y_score"]].rename(columns={"y_score": "s_o"}), how="inner")
            if len(j) < 20: continue
            j["pred_o"] = hard(j.s_o.values, j.y_true.values)
            cr = (j.pred == j.y_true).values; co = (j.pred_o == j.y_true).values
            n11, n10, n01, n00 = (cr & co).sum(), (cr & ~co).sum(), (~cr & co).sum(), (~cr & ~co).sum()
            from sklearn.metrics import cohen_kappa_score
            pid = j.patient_id.values
            diff = cr.astype(float) - co.astype(float)
            lo, hi = boot_ci(pid, diff)
            rows.append(dict(benchmark=bench, task=task, ref=ref, other=o, n=len(j), both_correct=n11,
                             only_ref=n10, only_other=n01, both_wrong=n00,
                             ref_win_frac_of_discordant=n10 / max(1, n10 + n01),
                             mcnemar_p=mcnemar_exact(n10, n01),
                             acc_ref=cr.mean(), acc_other=co.mean(), dacc=diff.mean(), dacc_lo=lo, dacc_hi=hi,
                             pearson_score=stats.pearsonr(j.y_score, j.s_o)[0],
                             spearman_score=stats.spearmanr(j.y_score, j.s_o)[0],
                             kappa=cohen_kappa_score(j.pred, j.pred_o),
                             mean_abs_dp=(j.y_score - j.s_o).abs().mean()))
            if o.startswith("EAGLE") and "+" not in o or o == "Full":
                jj = j.reset_index()
                jj["benchmark"], jj["task"], jj["other"] = bench, task, o
                jj["cat"] = np.select([cr & co, cr & ~co, ~cr & co], ["both_correct", "only_EAF", "only_other"], "both_wrong")
                slides.append(jj)
    return rows, slides

# survival per-patient concordance
def per_patient_cindex(df):
    out = []
    for key, g in df.groupby(["cohort", "endpoint", "seed", "fold"]):
        t, e, r = g.time.values, g.event.values, g.risk.values
        comp = (t[:, None] < t[None, :]) & (e[:, None] == 1)  # i fails before j
        corr = comp * ((r[:, None] > r[None, :]) + 0.5 * (r[:, None] == r[None, :]))
        num = corr.sum(1) + corr.sum(0); den = comp.sum(1) + comp.sum(0)
        out.append(pd.DataFrame(dict(cohort=key[0], endpoint=key[1], seed=key[2], patient_id=g.patient_id.values,
                                     num=num, den=den, risk_rank=g.risk_rank_in_fold.values)))
    o = pd.concat(out)
    o = o.groupby(["cohort", "endpoint", "patient_id"]).agg(num=("num", "sum"), den=("den", "sum"), rank=("risk_rank", "mean")).reset_index()
    o["pc"] = o.num / o.den.replace(0, np.nan)
    return o

def main():
    print("loading", flush=True)
    rows, slides = [], []
    # TCGA classification
    arms = load_runs("tcga_classification", None, None)
    per = {}
    for a, df in arms.items():
        per[a] = df.groupby(["task_id", "slide_id"]).agg(patient_id=("patient_id", "first"), y_true=("y_true", "first"),
                                                          y_score=("y_score", "mean"), cohort=("cohort", "first")).reset_index()
    print("tcga arms", list(per), flush=True)
    others = [a for a in per if a != "EAF"]
    r, s = compare_cls(per, "EAF", others, "tcga_classification", "tcga_v1"); rows += r; slides += s
    # EAGLE+EAF vs EAGLE (same k): does adding EAF to EAGLE change anything
    for k in (25, 100, 400):
        if f"EAGLE+EAF_k{k}" in per:
            r, _ = compare_cls(per, f"EAGLE+EAF_k{k}", [f"EAGLE_k{k}"], "tcga_classification", "tcga_v1"); rows += r
    # external
    arms = load_runs("tcga_cptac_external", None, None)
    pe = {}
    for a, df in arms.items():
        df = df[(df.classifier == "mlp") & (df.fold_or_ensemble.astype(str) == "ensemble")]
        pe[a] = df.groupby(["task_id", "slide_id"]).agg(patient_id=("patient_id", "first"), y_true=("y_true", "first"),
                                                         y_score=("y_score", "mean")).reset_index()
        pe[a]["cohort"] = pe[a].task_id.str.extract(r"cptac_(\w+?)_")[0].str.upper().radd("CPTAC-")
    r, s = compare_cls(pe, "EAF", [a for a in pe if a != "EAF"], "cptac_external", "cptac_v1"); rows += r; slides += s
    T = pd.DataFrame(rows)
    T.to_csv(f"{OUT}/classification_concordance.csv", index=False)
    print("cls done", len(T), flush=True)

    # slide characteristics
    S = pd.concat(slides, ignore_index=True)
    ds = np.where(S.benchmark == "cptac_external", "cptac_v1", "tcga_v1")
    S["n_tiles"] = [tile_count(d, c, sl) for d, c, sl in zip(ds, S.cohort, S.slide_id)]
    S["tss"] = np.where(S.benchmark == "tcga_classification", S.slide_id.str.slice(5, 7), "")
    S["tissue_area_mm2_approx"] = S.n_tiles * (512 * 0.5e-3) ** 2  # TITAN 512px @20x (0.5um/px) => 0.0655 mm2/tile
    S.drop(columns=["pred", "pred_o"]).to_csv(f"{OUT}/per_slide_discordance.csv", index=False)

    # characterisation: tile counts by category, EAF vs EAGLE_k*
    ch = []
    for (b, o), g in S.groupby(["benchmark", "other"]):
        for cat, h in g.groupby("cat"):
            ch.append(dict(benchmark=b, other=o, cat=cat, n=len(h), median_tiles=h.n_tiles.median(),
                           q25=h.n_tiles.quantile(.25), q75=h.n_tiles.quantile(.75), frac_pos=h.y_true.mean()))
        d = g[g.cat.isin(["only_EAF", "only_other"])]
        if d.n_tiles.notna().sum() > 20:
            u = stats.mannwhitneyu(d[d.cat == "only_EAF"].n_tiles.dropna(), d[d.cat == "only_other"].n_tiles.dropna())
            ch.append(dict(benchmark=b, other=o, cat="MWU_onlyEAF_vs_onlyOther_p", n=len(d), median_tiles=u.pvalue))
    pd.DataFrame(ch).to_csv(f"{OUT}/discordant_slide_size.csv", index=False)

    # EAF win rate on discordant slides by tile-count quartile (pooled over tasks, within benchmark)
    qs = []
    for (b, o), g in S.groupby(["benchmark", "other"]):
        g = g.dropna(subset=["n_tiles"]).copy()
        if len(g) == 0: continue
        g["q"] = pd.qcut(g.n_tiles.rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
        for q, h in g.groupby("q", observed=True):
            ne, no = (h.cat == "only_EAF").sum(), (h.cat == "only_other").sum()
            qs.append(dict(benchmark=b, other=o, tile_quartile=q, tiles_min=h.n_tiles.min(), tiles_max=h.n_tiles.max(),
                           n_slide_task=len(h), only_EAF=ne, only_other=no, discord_rate=(ne + no) / len(h),
                           EAF_win_frac=ne / max(1, ne + no), mcnemar_p=mcnemar_exact(ne, no)))
    Q = pd.DataFrame(qs); Q.to_csv(f"{OUT}/win_rate_by_tile_quartile.csv", index=False)

    # by TSS (TCGA), EAF vs EAGLE_k100
    g = S[(S.benchmark == "tcga_classification") & (S.other == "EAGLE_k100")]
    t = g.groupby("tss").agg(n=("cat", "size"), only_EAF=("cat", lambda x: (x == "only_EAF").sum()),
                             only_other=("cat", lambda x: (x == "only_other").sum())).reset_index()
    t["discord_rate"] = (t.only_EAF + t.only_other) / t.n
    t.sort_values("n", ascending=False).to_csv(f"{OUT}/discordance_by_tss_vs_eagle_k100.csv", index=False)
    # by class
    cl = S.groupby(["benchmark", "other", "y_true"]).agg(n=("cat", "size"), only_EAF=("cat", lambda x: (x == "only_EAF").sum()),
                                                        only_other=("cat", lambda x: (x == "only_other").sum())).reset_index()
    cl.to_csv(f"{OUT}/discordance_by_class.csv", index=False)

    # pooled summary with patient-clustered bootstrap
    summ = []
    for (b, o), g in S.groupby(["benchmark", "other"]):
        w = (g.cat == "only_EAF").astype(float).values - (g.cat == "only_other").astype(float).values
        lo, hi = boot_ci(g.patient_id.values, w)
        ne, no = (g.cat == "only_EAF").sum(), (g.cat == "only_other").sum()
        summ.append(dict(benchmark=b, other=o, n_slide_task=len(g), only_EAF=ne, only_other=no,
                         discord_rate=(ne + no) / len(g), EAF_win_frac=ne / max(1, ne + no),
                         net_acc_gain_EAF=w.mean(), ci_lo=lo, ci_hi=hi, mcnemar_p=mcnemar_exact(ne, no)))
    pd.DataFrame(summ).to_csv(f"{OUT}/summary_pooled.csv", index=False)
    print("slides done", flush=True)

    # ---------------- survival ----------------
    arms = load_runs("tcga_survival", None, None)
    pc = {a: per_patient_cindex(df) for a, df in arms.items()}
    srows, sp = [], []
    key = ["cohort", "endpoint", "patient_id"]
    for o in [a for a in pc if a != "EAF"]:
        j = pc["EAF"].merge(pc[o], on=key, suffixes=("", "_o"))
        for (c, e), g in j.groupby(["cohort", "endpoint"]):
            g = g.dropna(subset=["pc", "pc_o"])
            d = g.pc - g.pc_o
            srows.append(dict(cohort=c, endpoint=e, other=o, n=len(g), spearman_rank=stats.spearmanr(g["rank"], g.rank_o)[0],
                              mean_abs_drank=(g["rank"] - g.rank_o).abs().mean(),
                              EAF_better=(d > 0.1).sum(), other_better=(d < -0.1).sum(),
                              mean_dpc=d.mean(), sign_p=mcnemar_exact((d > 0.1).sum(), (d < -0.1).sum())))
        j["other"] = o; sp.append(j)
    SV = pd.DataFrame(srows); SV.to_csv(f"{OUT}/survival_patient_concordance.csv", index=False)
    SP = pd.concat(sp)
    # tile counts for survival patients: max tiles over the patient's slides (from classification table not available) -> skip
    ss = []
    for o, g in SP.groupby("other"):
        g = g.dropna(subset=["pc", "pc_o"]); d = (g.pc - g.pc_o).values
        lo, hi = boot_ci(g.patient_id.values, d)
        ss.append(dict(other=o, n_patient_endpoint=len(g), mean_dpc=d.mean(), ci_lo=lo, ci_hi=hi,
                       EAF_better=(d > 0.1).sum(), other_better=(d < -0.1).sum(),
                       median_spearman_rank=SV[SV.other == o].spearman_rank.median()))
    pd.DataFrame(ss).to_csv(f"{OUT}/survival_summary.csv", index=False)
    print("surv done", flush=True)

    # ---------------- figures ----------------
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, b in enumerate(["tcga_classification", "cptac_external"]):
        for o, c in [("EAGLE_k25", "#9ab"), ("EAGLE_k100", "#468"), ("EAGLE_k400", "#123"), ("Full", "#c63")]:
            h = Q[(Q.benchmark == b) & (Q.other == o)]
            if len(h): ax[i].plot(h.tile_quartile.astype(str), h.EAF_win_frac, "o-", color=c, label=f"EAF vs {o}")
        ax[i].axhline(.5, color="grey", lw=.8, ls="--"); ax[i].set_ylim(0.2, 0.8)
        ax[i].set_title(b); ax[i].set_xlabel("slide tile-count quartile"); ax[i].set_ylabel("EAF win fraction (discordant)")
    ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_win_by_tile_quartile.png", dpi=150); plt.close(fig)

    t = T[(T.ref == "EAF") & (T.other.isin(["EAGLE_k25", "EAGLE_k100", "EAGLE_k400", "Full"]))]
    piv = t.pivot_table(index=["benchmark", "task"], columns="other", values="dacc")
    fig, ax = plt.subplots(figsize=(6, max(4, .18 * len(piv))))
    im = ax.imshow(piv.values, cmap="RdBu", vmin=-.08, vmax=.08, aspect="auto")
    ax.set_yticks(range(len(piv))); ax.set_yticklabels([x[1] for x in piv.index], fontsize=6)
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns, fontsize=7)
    fig.colorbar(im, label="acc(EAF) - acc(other)"); ax.set_title("Per-task net accuracy gain of EAF", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_task_dacc_heatmap.png", dpi=150); plt.close(fig)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
