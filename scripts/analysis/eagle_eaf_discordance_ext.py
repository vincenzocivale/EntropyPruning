"""Roadmap 3.3 extension: EAF vs EAGLE (and Full) discordance on the PathoBench-format benchmarks
(pathobench_panel [BRACS only has EAGLE arms], SURGEN, Valentino surv, Valentino BRAF, CPTAC-ext),
plus a cross-benchmark EAF-vs-EAGLE summary (k25 native config and k-curve k25/k100/k400) that
also folds in the TCGA / CPTAC-external / TCGA-survival tables of eagle_eaf_discordance.py.

Arms are resolved from run_provenance.json cache_roots (the 'eaf_keep15' key points to an EAGLE
cache in the EAGLE runs). EAF = src01_keep15. CPU only, single process.
Conventions as in eagle_eaf_discordance.py: per sample, scores averaged over all test
appearances (folds / repeated splits / seeds); binary -> prevalence-matched threshold;
multiclass -> argmax; survival -> per-patient pairwise concordance within (dataset, task, fold).
"""
import glob, json, os, re, sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eagle_eaf_discordance import mcnemar_exact, hard, boot_ci, OUT, RES

ARMRE = re.compile(r"bl__eagle__k(\d+)(?:_virchow2(eaf)?__(none|tile)__meanpool|__(tile_wsi)__titan)")

def arm_label(cache):
    a = cache.split("/caches/wsi_eaf/")[-1].split("/")[1]
    if a == "src01_keep15": return "EAF"
    if a == "titan": return "Full"
    m = ARMRE.fullmatch(a)
    if not m: return None
    k = m.group(1)
    if m.group(4): return f"EAGLE+TileWSI-EAF_k{k}"
    return f"EAGLE{'+EAF' if m.group(2) else ''}_k{k}"

BENCH = {"pathobench_panel": "pathobench_panel/pathobench_panel_v1",
         "surgen": "pathobench_extension/pathobench_extension_v1/surgen",
         "valentino_surv": "pathobench_extension/pathobench_extension_v1/valentino_surv",
         "valentino_braf": "pathobench_extension/pathobench_extension_v1/valentino_braf",
         "cptac_ext": "pathobench_extension/pathobench_extension_v1/cptac_ext"}

def load(bench):
    arms, src = {}, {}
    for d in sorted(glob.glob(f"{RES}/{BENCH[bench]}/*/")):
        try: p = json.load(open(d + "run_provenance.json"))
        except Exception: continue
        if not os.path.exists(d + "predictions.csv"): continue
        need = {}
        for rep, v in p.get("cache_roots", {}).items():
            v0 = list(v.values())[0] if isinstance(v, dict) and v else v
            a = arm_label(str(v0))
            if a and a not in arms: need[rep] = a
        if not need: continue
        df = pd.read_csv(d + "predictions.csv")
        for rep, a in need.items():
            arms[a] = df[df.representation == rep].copy(); src[a] = os.path.basename(d.rstrip("/"))
    return arms, src

def probs(s):
    return np.array([float(x) for x in str(s).split(";")])

def cls_table(df):
    df = df[df.y_score.notna() & df.y_true.notna()].copy()
    if df.empty: return None
    df["P"] = df.y_score.map(probs)
    rows = []
    for (ds, t, sid), g in df.groupby(["dataset", "task", "sample_id"]):
        P = np.mean(np.stack(g.P.values), 0)
        rows.append((ds, t, sid, g.case_id.iloc[0], int(g.y_true.iloc[0]), P))
    return pd.DataFrame(rows, columns=["dataset", "task", "sample_id", "case_id", "y_true", "P"])

def compare_cls(bench, A, B, a, b):
    rows, sl = [], []
    j = A.merge(B[["dataset", "task", "sample_id", "P"]], on=["dataset", "task", "sample_id"], suffixes=("", "_o"))
    for (ds, t), g in j.groupby(["dataset", "task"]):
        if len(g) < 20: continue
        y = g.y_true.values
        Pa, Pb = np.stack(g.P.values), np.stack(g.P_o.values)
        if Pa.shape[1] == 1 or Pa.shape[1] == 2:
            sa = Pa[:, -1]; sb = Pb[:, -1]
            pa, pb = hard(sa, y), hard(sb, y)
            r = stats.pearsonr(sa, sb)[0]; dp = np.abs(sa - sb).mean()
        else:
            pa, pb = Pa.argmax(1), Pb.argmax(1)
            r = stats.pearsonr(Pa.ravel(), Pb.ravel())[0]; dp = np.abs(Pa - Pb).sum(1).mean() / 2
        ca, cb = pa == y, pb == y
        diff = ca.astype(float) - cb
        lo, hi = boot_ci(g.case_id.values, diff)
        n10, n01 = (ca & ~cb).sum(), (~ca & cb).sum()
        rows.append(dict(benchmark=bench, dataset=ds, task=t, ref=a, other=b, n=len(g), n_classes=Pa.shape[1],
                         both_correct=(ca & cb).sum(), only_ref=n10, only_other=n01, both_wrong=(~ca & ~cb).sum(),
                         ref_win_frac_of_discordant=n10 / max(1, n10 + n01), mcnemar_p=mcnemar_exact(n10, n01),
                         acc_ref=ca.mean(), acc_other=cb.mean(), dacc=diff.mean(), dacc_lo=lo, dacc_hi=hi,
                         pearson_score=r, kappa=cohen_kappa_score(pa, pb), mean_abs_dp=dp))
        sl.append(pd.DataFrame(dict(benchmark=bench, dataset=ds, task=t, other=b, sample_id=g.sample_id.values,
                                    case_id=g.case_id.values, y_true=y, cat=np.select([ca & cb, ca & ~cb, ~ca & cb],
                                    ["both_correct", "only_EAF", "only_other"], "both_wrong"))))
    return rows, sl

def surv_pc(df):
    df = df[df.risk.notna() & df.time.notna() & df.event.notna()]
    if df.empty: return None
    out = []
    for key, g in df.groupby(["dataset", "task", "fold"]):
        t, e, r = g.time.values, g.event.values, g.risk.values
        comp = (t[:, None] < t[None, :]) & (e[:, None] == 1)
        corr = comp * ((r[:, None] > r[None, :]) + 0.5 * (r[:, None] == r[None, :]))
        out.append(pd.DataFrame(dict(dataset=key[0], task=key[1], case_id=g.case_id.values,
                                     num=corr.sum(1) + corr.sum(0), den=comp.sum(1) + comp.sum(0),
                                     rank=stats.rankdata(r) / len(r))))
    o = pd.concat(out).groupby(["dataset", "task", "case_id"]).agg(num=("num", "sum"), den=("den", "sum"), rank=("rank", "mean")).reset_index()
    o["pc"] = o.num / o.den.replace(0, np.nan)
    return o

def main():
    crow, srow, slides, prov = [], [], [], []
    for bench in BENCH:
        arms, src = load(bench)
        print(bench, sorted(arms), flush=True)
        prov += [dict(benchmark=bench, arm=a, run=r) for a, r in src.items()]
        if "EAF" not in arms: continue
        others = [a for a in arms if a != "EAF"]
        C = {a: cls_table(df) for a, df in arms.items()}
        if C["EAF"] is not None:
            for o in others:
                if C[o] is None: continue
                r, s = compare_cls(bench, C["EAF"], C[o], "EAF", o); crow += r; slides += s
            for k in (25, 100, 400):
                for v in ("EAGLE+EAF", "EAGLE+TileWSI-EAF"):
                    if f"{v}_k{k}" in C and f"EAGLE_k{k}" in C and C[f"{v}_k{k}"] is not None:
                        r, _ = compare_cls(bench, C[f"{v}_k{k}"], C[f"EAGLE_k{k}"], f"{v}_k{k}", f"EAGLE_k{k}"); crow += r
        S = {a: surv_pc(df) for a, df in arms.items()}
        if S["EAF"] is not None:
            for o in others:
                if S[o] is None: continue
                j = S["EAF"].merge(S[o], on=["dataset", "task", "case_id"], suffixes=("", "_o")).dropna(subset=["pc", "pc_o"])
                for (ds, t), g in j.groupby(["dataset", "task"]):
                    d = (g.pc - g.pc_o).values
                    lo, hi = boot_ci(g.case_id.values, d)
                    srow.append(dict(benchmark=bench, dataset=ds, task=t, other=o, n=len(g),
                                     spearman_rank=stats.spearmanr(g["rank"], g.rank_o)[0],
                                     EAF_better=(d > .1).sum(), other_better=(d < -.1).sum(),
                                     mean_dpc=d.mean(), ci_lo=lo, ci_hi=hi,
                                     sign_p=mcnemar_exact((d > .1).sum(), (d < -.1).sum())))
    pd.DataFrame(prov).to_csv(f"{OUT}/ext_arm_provenance.csv", index=False)
    T = pd.DataFrame(crow); T.to_csv(f"{OUT}/ext_classification_concordance.csv", index=False)
    SV = pd.DataFrame(srow); SV.to_csv(f"{OUT}/ext_survival_patient_concordance.csv", index=False)
    SL = pd.concat(slides, ignore_index=True); SL.to_csv(f"{OUT}/ext_per_sample_discordance.csv", index=False)

    # pooled per benchmark (classification)
    summ = []
    for (b, o), g in SL.groupby(["benchmark", "other"]):
        w = (g.cat == "only_EAF").astype(float).values - (g.cat == "only_other").astype(float).values
        lo, hi = boot_ci(g.case_id.astype(str).values, w)
        ne, no = (g.cat == "only_EAF").sum(), (g.cat == "only_other").sum()
        summ.append(dict(benchmark=b, kind="classification", other=o, n_units=len(g), only_EAF=ne, only_other=no,
                         discord_rate=(ne + no) / len(g), EAF_win_frac=ne / max(1, ne + no),
                         effect=w.mean(), ci_lo=lo, ci_hi=hi, p=mcnemar_exact(ne, no)))
    E = pd.DataFrame(summ)
    # survival per benchmark (pool tasks by patient-weighted mean of task-level means)
    for (b, o), g in SV.groupby(["benchmark", "other"]):
        summ.append(dict(benchmark=b, kind="survival", other=o, n_units=g.n.sum(), only_EAF=g.EAF_better.sum(),
                         only_other=g.other_better.sum(), EAF_win_frac=g.EAF_better.sum() / max(1, g.EAF_better.sum() + g.other_better.sum()),
                         effect=np.average(g.mean_dpc, weights=g.n), ci_lo=np.nan, ci_hi=np.nan,
                         p=mcnemar_exact(g.EAF_better.sum(), g.other_better.sum()), median_spearman_rank=g.spearman_rank.median()))
    # fold in earlier TCGA / CPTAC-external / TCGA survival results
    P0 = pd.read_csv(f"{OUT}/summary_pooled.csv")
    for _, r in P0.iterrows():
        summ.append(dict(benchmark=r.benchmark, kind="classification", other=r.other, n_units=r.n_slide_task,
                         only_EAF=r.only_EAF, only_other=r.only_other, discord_rate=r.discord_rate,
                         EAF_win_frac=r.EAF_win_frac, effect=r.net_acc_gain_EAF, ci_lo=r.ci_lo, ci_hi=r.ci_hi, p=r.mcnemar_p))
    S0 = pd.read_csv(f"{OUT}/survival_summary.csv")
    for _, r in S0.iterrows():
        summ.append(dict(benchmark="tcga_survival", kind="survival", other=r.other, n_units=r.n_patient_endpoint,
                         only_EAF=r.EAF_better, only_other=r.other_better,
                         EAF_win_frac=r.EAF_better / (r.EAF_better + r.other_better), effect=r.mean_dpc,
                         ci_lo=r.ci_lo, ci_hi=r.ci_hi, p=mcnemar_exact(int(r.EAF_better), int(r.other_better)),
                         median_spearman_rank=r.median_spearman_rank))
    A = pd.DataFrame(summ)
    A.to_csv(f"{OUT}/all_benchmarks_summary.csv", index=False)
    # agreement per benchmark x arm from task tables
    T0 = pd.read_csv(f"{OUT}/classification_concordance.csv")
    T0 = T0.assign(dataset=T0.benchmark)
    TT = pd.concat([T0, T], ignore_index=True)
    ag = TT[TT.ref == "EAF"].groupby(["benchmark", "other"]).agg(n_tasks=("task", "size"), median_pearson=("pearson_score", "median"),
                                                               median_kappa=("kappa", "median"), median_abs_dp=("mean_abs_dp", "median"),
                                                               mean_dacc=("dacc", "mean"), n_task_p05=("mcnemar_p", lambda p: (p < .05).sum())).reset_index()
    ag.to_csv(f"{OUT}/all_benchmarks_agreement.csv", index=False)
    # k25 dedicated + k-curve
    A["k"] = A.other.str.extract(r"^EAGLE_k(\d+)$")[0]
    K = A[A.k.notna()].merge(ag, on=["benchmark", "other"], how="left")
    K["k"] = K.k.astype(int); K = K.sort_values(["kind", "benchmark", "k"])
    K.to_csv(f"{OUT}/eaf_vs_eagle_k_curve.csv", index=False)
    K[K.k == 25].to_csv(f"{OUT}/eaf_vs_eagle_k25_summary.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for i, kind in enumerate(["classification", "survival"]):
        h = K[K.kind == kind]
        for b, g in h.groupby("benchmark"):
            g = g.assign(ki=g.k).sort_values("ki")
            ax[i].errorbar(g.ki, g.effect, yerr=[g.effect - g.ci_lo, g.ci_hi - g.effect] if g.ci_lo.notna().all() else None,
                           marker="o", capsize=2, label=b)
        ax[i].axhline(0, color="grey", lw=.8, ls="--"); ax[i].set_xscale("log"); ax[i].set_xticks([25, 100, 400]); ax[i].set_xticklabels(["25", "100", "400"])
        ax[i].set_xlabel("EAGLE k"); ax[i].set_ylabel("net accuracy gain of EAF" if kind == "classification" else "mean per-patient concordance diff (EAF-EAGLE)")
        ax[i].set_title(kind); ax[i].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_eaf_vs_eagle_k_curve.png", dpi=150); plt.close(fig)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
