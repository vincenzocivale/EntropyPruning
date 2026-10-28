"""Where does EAF beat EAGLE? Signal-localisation analysis (H1 lesion size, H2 diffuseness D, H3 purity).

Pre-registered protocol: results_signal_localisation/PROTOCOL.md (sha256 recorded in report).
CPU only, analysis only; reads existing predictions. Run with nice -n 19, OMP_NUM_THREADS<=4.
Outputs: $EAF_WSI_ROOT/results/analysis/signal_localisation/
"""
import glob, json, os, re, sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eagle_eaf_discordance import load_runs, mcnemar_exact, RES, OUT as DISC_OUT

ROOT = os.environ.get("EAF_WSI_ROOT", "/data2/home/vcivale/data/WSI")
OUT = f"{ROOT}/results/analysis/signal_localisation"
os.makedirs(OUT, exist_ok=True)
CAM = f"{ROOT}/results/wsi_eaf/evaluation/wsi_eval_camelyon_conch15_titan"
MAN = f"{ROOT}/manifests"
NB = 2000
RNG = np.random.default_rng(20261024)

EAF, EAG = "src01_keep15", "bl__eagle__k25_virchow2__none__meanpool"
RND = "bl__random_k__r0.05_s0__none__titan"
ARM = {"src01_keep15": "EAF", "titan": "Full", RND: "Random5"}
for k in (25, 100, 400):
    ARM[f"bl__eagle__k{k}_virchow2__none__meanpool"] = f"EAGLE_k{k}"

def cache_arm(v):
    v0 = list(v.values())[0] if isinstance(v, dict) and v else v
    a = str(v0).split("/caches/wsi_eaf/")[-1].split("/")
    return ARM.get(a[1]) if len(a) > 1 else None

# ---------------- metrics ----------------
def auroc(y, P):
    y = np.asarray(y)
    if len(np.unique(y)) < 2: return np.nan
    P = np.asarray(P)
    if P.ndim == 1: return roc_auc_score(y, P)
    if P.shape[1] == 2: return roc_auc_score(y, P[:, 1])
    classes = np.unique(y)
    return np.mean([roc_auc_score(y == c, P[:, int(c)]) for c in classes])

def cindex(t, e, r):
    t, e, r = map(np.asarray, (t, e, r))
    comp = (t[:, None] < t[None, :]) & (e[:, None] == 1)
    if comp.sum() == 0: return np.nan
    conc = (r[:, None] > r[None, :]) + 0.5 * (r[:, None] == r[None, :])
    return (comp * conc).sum() / comp.sum()

# ---------------- task-level table (all benchmarks) ----------------
def group_of(bench, task):
    t = task.lower()
    if bench == "camelyon": return "localised-lesion"
    if bench.endswith("survival") or bench in ("valentino_surv",) or "died_within" in t or "progression" in t or task.split("|")[-1] in ("OS", "PFS", "OS_VALENTINO", "PFS_VALENTINO"):
        return "survival/prognosis"
    if t.startswith(("n_status", "m_status", "sidedness")): return "staging/other"
    if any(s in t for s in ("subtype", "slidelevel", "grade", "grading", "immune_class", "synapto", "lymphovas", "tils")):
        return "subtyping/morphology"
    return "molecular"

rows = []
def add(bench, task, kind, metrics, n):
    r = dict(benchmark=bench, task=task, kind=kind, n=n, group=group_of(bench, task))
    r.update({f"m_{a}": v for a, v in metrics.items()})
    rows.append(r)

# TCGA classification / CPTAC external (slide level, scores averaged over seeds)
for bench in ("tcga_classification", "tcga_cptac_external"):
    arms = load_runs(bench, None, None)
    arms = {a: d for a, d in arms.items() if a in ("EAF", "Full") or re.fullmatch(r"EAGLE_k\d+", a)}
    per = {a: d.groupby(["task_id", "slide_id"]).agg(y=("y_true", "first"), s=("y_score", "mean")).reset_index() for a, d in arms.items()}
    for task in sorted(per["EAF"].task_id.unique()):
        base = per["EAF"][per["EAF"].task_id == task][["slide_id", "y"]]
        m = {}
        for a, d in per.items():
            j = base.merge(d[d.task_id == task][["slide_id", "s"]], on="slide_id")
            m[a] = auroc(j.y, j.s) if len(j) >= 20 else np.nan
        add("cptac_external" if "cptac" in bench else bench, task, "classification", m, len(base))

# TCGA survival
arms = load_runs("tcga_survival", None, None)
for (coh, ep), _ in arms["EAF"].groupby(["cohort", "endpoint"]):
    m = {}
    for a, d in arms.items():
        if a not in ("EAF", "Full") and not re.fullmatch(r"EAGLE_k\d+", a): continue
        g = d[(d.cohort == coh) & (d.endpoint == ep)]
        cs = [cindex(x.time, x.event, x.risk) for _, x in g.groupby(["seed", "fold"])]
        m[a] = np.nanmean(cs) if cs else np.nan
    add("tcga_survival", f"{coh}|{ep}", "survival", m, arms["EAF"][(arms["EAF"].cohort == coh) & (arms["EAF"].endpoint == ep)].patient_id.nunique())

# PathoBench-format benchmarks
EXT = {"pathobench_panel": "pathobench_panel/pathobench_panel_v1",
       "surgen": "pathobench_extension/pathobench_extension_v1/surgen",
       "valentino_surv": "pathobench_extension/pathobench_extension_v1/valentino_surv",
       "valentino_braf": "pathobench_extension/pathobench_extension_v1/valentino_braf",
       "cptac_ext": "pathobench_extension/pathobench_extension_v1/cptac_ext"}
def load_ext(bench):
    arms = {}
    for d in sorted(glob.glob(f"{RES}/{EXT[bench]}/*/")):
        try: p = json.load(open(d + "run_provenance.json"))
        except Exception: continue
        if not os.path.exists(d + "predictions.csv"): continue
        need = {rep: cache_arm(v) for rep, v in p.get("cache_roots", {}).items()}
        need = {r: a for r, a in need.items() if a and a not in arms}
        if not need: continue
        df = pd.read_csv(d + "predictions.csv")
        for rep, a in need.items(): arms[a] = df[df.representation == rep].copy()
    return arms
def P(s): return np.array([float(x) for x in str(s).split(";")])
for bench in EXT:
    arms = load_ext(bench)
    if "EAF" not in arms: print("no EAF", bench); continue
    for (ds, task), g0 in arms["EAF"].groupby(["dataset", "task"]):
        m, n = {}, g0.sample_id.nunique()
        for a, d in arms.items():
            g = d[(d.dataset == ds) & (d.task == task)]
            if g.empty: m[a] = np.nan; continue
            if g.y_score.notna().any():
                g = g[g.y_score.notna() & g.y_true.notna()]
                ys, Ps = [], []
                for sid, x in g.groupby("sample_id"):
                    ys.append(x.y_true.iloc[0]); Ps.append(np.mean(np.stack([P(v) for v in x.y_score]), 0))
                if len(ys) < 20: m[a] = np.nan; continue
                Pm = np.stack(Ps); kind = "classification"
                try: m[a] = auroc(np.asarray(ys).astype(int), Pm[:, 0] if Pm.shape[1] == 1 else Pm)
                except Exception as ex: print("auroc fail", bench, ds, task, a, ex); m[a] = np.nan
            else:
                g = g[g.risk.notna()]
                cs = [cindex(x.time, x.event, x.risk) for _, x in g.groupby("fold")]
                m[a] = np.nanmean(cs); kind = "survival"
        add(bench, f"{ds}|{task}", kind, m, n)

# CAMELYON
cam = {}
for t, sub in (("c16_metastasis", "c16_metastasis"), ("c17_binary", "c17_slide"), ("c16_to_c17_binary", "c16_to_c17_binary")):
    d = pd.read_csv(f"{CAM}/{sub}/seed_42/predictions.csv.gz")
    cam[t] = d
    full = d.drop_duplicates("slide_id")
    m = {"Full": auroc(full.y, full.score_full)}
    for a, lab in ARM.items():
        if a == "titan": continue
        x = d[d.arm == a]
        if len(x): m[lab] = auroc(x.y, x.score_arm)
    add("camelyon", t, "classification", m, len(full))

T = pd.DataFrame(rows)
T["delta_k25"] = T.m_EAF - T.m_EAGLE_k25
T["D"] = (T.m_Random5 - 0.5) / (T.m_Full - 0.5)
T["D_ratio"] = T.m_Random5 / T.m_Full
T["included"] = T.delta_k25.notna()
T.to_csv(f"{OUT}/task_table.csv", index=False)
print(T[["benchmark", "task", "group", "delta_k25", "D"]].to_string())

# ---------------- H2 ----------------
H = T[T.included & T.D.notna()].copy()
def sp(x, y): return stats.spearmanr(x, y)[0] if len(x) > 2 else np.nan
rho, prho = stats.spearmanr(H.delta_k25, H.D) if len(H) > 2 else (np.nan, np.nan)
bs = [sp(H.delta_k25.values[i], H.D.values[i]) for i in (RNG.integers(0, len(H), len(H)) for _ in range(NB))]
rho2 = sp(H.delta_k25, H.D_ratio)
h2 = dict(n_tasks_with_D=len(H), n_tasks_total=int(T.included.sum()), spearman=rho, spearman_p=prho,
          ci_lo=np.nanpercentile(bs, 2.5), ci_hi=np.nanpercentile(bs, 97.5), spearman_D_ratio=rho2,
          pearson=stats.pearsonr(H.delta_k25, H.D)[0] if len(H) > 2 else np.nan)
pd.DataFrame([h2]).to_csv(f"{OUT}/h2_summary.csv", index=False)
print("H2", h2)
GC = {"localised-lesion": "#d62728", "subtyping/morphology": "#1f77b4", "molecular": "#2ca02c",
      "survival/prognosis": "#9467bd", "staging/other": "#7f7f7f"}
fig, ax = plt.subplots(figsize=(5.2, 4))
for _, r in H.iterrows():
    ax.scatter(r.D, r.delta_k25, c=GC[r.group], s=40)
    ax.annotate(r.task.split("|")[-1][:18], (r.D, r.delta_k25), fontsize=7, xytext=(3, 3), textcoords="offset points")
for g, c in GC.items():
    if g in set(H.group): ax.scatter([], [], c=c, label=g)
ax.axhline(0, c="k", lw=0.6)
ax.set_xlabel("D = (AUROC random 5% − 0.5) / (AUROC Full − 0.5)")
ax.set_ylabel("Δ AUROC (EAF − EAGLE k25)")
ax.set_title(f"Spearman ρ={rho:.2f} [{h2['ci_lo']:.2f},{h2['ci_hi']:.2f}], n={len(H)}", fontsize=9)
ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{OUT}/fig_h2_delta_vs_D.png", dpi=200); plt.close(fig)

# ---------------- task-type groups ----------------
G = []
for g, x in T[T.included].groupby("group"):
    v = x.delta_k25.values
    b = [v[RNG.integers(0, len(v), len(v))].mean() for _ in range(NB)]
    for kind, xx in [("all", x)] + list(x.groupby("kind")):
        pass
    G.append(dict(group=g, n_tasks=len(v), n_classification=int((x.kind == "classification").sum()), mean_delta=v.mean(),
                  median_delta=np.median(v), n_pos=int((v > 0).sum()), ci_lo=np.percentile(b, 2.5), ci_hi=np.percentile(b, 97.5)))
pd.DataFrame(G).to_csv(f"{OUT}/group_summary.csv", index=False)
print(pd.DataFrame(G).to_string())

# ---------------- H1 ----------------
lab17 = pd.read_csv(f"{MAN}/camelyon17_v1/labels.csv")
st = pd.concat([pd.read_csv(f"{MAN}/camelyon1{i}_v1/annotation_strata.csv") for i in (6, 7)])
H1, PS = [], []
def boot_auc_delta(pos_e, pos_g, neg_e, neg_g, cl_pos, cl_neg):
    """bootstrap clusters (patients) jointly over positives+negatives."""
    def auc(p, n): return (np.mean(p[:, None] > n[None, :]) + 0.5 * np.mean(p[:, None] == n[None, :])) if len(p) and len(n) else np.nan
    est = auc(pos_e, neg_e) - auc(pos_g, neg_g)
    ue = np.unique(np.concatenate([cl_pos, cl_neg]))
    ip = {u: np.where(cl_pos == u)[0] for u in ue}; ineg = {u: np.where(cl_neg == u)[0] for u in ue}
    out = []
    for _ in range(NB):
        s = RNG.choice(ue, len(ue))
        a = np.concatenate([ip[u] for u in s]).astype(int); b = np.concatenate([ineg[u] for u in s]).astype(int)
        if len(a) == 0 or len(b) == 0: continue
        out.append(auc(pos_e[a], neg_e[b]) - auc(pos_g[a], neg_g[b]))
    return est, auc(pos_e, neg_e), auc(pos_g, neg_g), np.percentile(out, 2.5), np.percentile(out, 97.5), np.array(out)

for task, d in cam.items():
    e = d[d.arm == EAF].set_index("slide_id"); g = d[d.arm == EAG].set_index("slide_id")
    j = e[["y", "score_arm"]].rename(columns={"score_arm": "sE"}).join(g[["score_arm"]].rename(columns={"score_arm": "sG"}), how="inner")
    j = j.join(st.set_index("slide_id")[["tumour_area_mm2", "lesion"]].rename(columns={"lesion": "ann_lesion"}), how="left")
    if task == "c16_metastasis":
        j["patient"] = j.index
        pos = j[j.y == 1].copy()
        q = pos.tumour_area_mm2.quantile([1 / 3, 2 / 3]).values
        pos["stratum"] = np.where(pos.tumour_area_mm2.isna(), "no_area", np.where(pos.tumour_area_mm2 <= q[0], "T1_small", np.where(pos.tumour_area_mm2 <= q[1], "T2_mid", "T3_large")))
        order = ["T1_small", "T2_mid", "T3_large"]
    else:
        L = lab17.set_index("slide_id")
        j["patient"] = L.loc[j.index, "patient_id"].values
        j["stratum"] = L.loc[j.index, "lesion"].values
        pos = j[j.y == 1].copy()
        order = ["itc", "micro", "macro"]
    neg = j[j.y == 0]
    boots = {}
    for s in order + ["all_pos"]:
        p = pos if s == "all_pos" else pos[pos.stratum == s]
        est, aE, aG, lo, hi, bb = boot_auc_delta(p.sE.values, p.sG.values, neg.sE.values, neg.sG.values, p.patient.values, neg.patient.values)
        boots[s] = (est, bb)
        H1.append(dict(task=task, stratum=s, n_pos=len(p), n_neg=len(neg), auroc_EAF=aE, auroc_EAGLE_k25=aG, delta=est, ci_lo=lo, ci_hi=hi,
                       median_area_mm2=p.tumour_area_mm2.median()))
    # contrast smallest - largest: paired bootstrap not shared; use independent percentile of difference of boot draws
    m = min(len(boots[order[0]][1]), len(boots[order[-1]][1]))
    C = boots[order[0]][0] - boots[order[-1]][0]
    cd = boots[order[0]][1][:m] - boots[order[-1]][1][:m]
    H1.append(dict(task=task, stratum=f"contrast_{order[0]}_minus_{order[-1]}", delta=C, ci_lo=np.percentile(cd, 2.5), ci_hi=np.percentile(cd, 97.5)))
    # per-slide
    ne, ng = np.sort(neg.sE.values), np.sort(neg.sG.values)
    pos["rE"] = np.searchsorted(ne, pos.sE.values, "left") / len(ne)
    pos["rG"] = np.searchsorted(ng, pos.sG.values, "left") / len(ng)
    pos["d_slide"] = pos.rE - pos.rG
    pos["task"] = task
    pa = pos[pos.tumour_area_mm2.notna()]
    r, p = stats.spearmanr(pa.d_slide, pa.tumour_area_mm2)
    H1.append(dict(task=task, stratum="per_slide_spearman_d_vs_area", n_pos=len(pa), delta=r, ci_lo=np.nan, ci_hi=np.nan, median_area_mm2=p))
    PS.append(pos.reset_index())
H1 = pd.DataFrame(H1); H1.to_csv(f"{OUT}/h1_lesion_size.csv", index=False)
pd.concat(PS).to_csv(f"{OUT}/h1_per_positive_slide.csv", index=False)
print(H1.to_string())
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for ax, task in zip(axs, cam):
    x = H1[(H1.task == task) & ~H1.stratum.str.startswith(("contrast", "per_slide", "all_pos"))]
    ax.errorbar(range(len(x)), x.delta, yerr=[x.delta - x.ci_lo, x.ci_hi - x.delta], fmt="o", c="k", capsize=3)
    ax.set_xticks(range(len(x))); ax.set_xticklabels([f"{s}\n(n={int(n)})" for s, n in zip(x.stratum, x.n_pos)], fontsize=8)
    ax.axhline(0, c="grey", lw=0.6); ax.set_title(task, fontsize=9)
axs[0].set_ylabel("Δ AUROC vs negatives (EAF − EAGLE k25)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_h1_delta_vs_lesion_size.png", dpi=200); plt.close(fig)

# ---------------- H3 ----------------
ab = pd.read_csv(f"{OUT}/inputs/absolute.txt", sep="\t")
ab = ab[(ab["call status"] == "called") & ab["array"].str.endswith("-01")]
ab["patient_id"] = ab["array"].str[:12]
pur = ab.groupby("patient_id").purity.mean()
ps = pd.read_csv(f"{DISC_OUT}/per_slide_discordance.csv")
ps = ps[ps.benchmark == "tcga_classification"]
pats = pd.Index(ps.patient_id.unique())
pp = pur.reindex(pats).dropna()
cut = pp.quantile([1 / 3, 2 / 3]).values
H3 = []
for other in ("EAGLE_k25", "EAGLE_k100"):
    x = ps[ps.other == other].copy()
    x["purity"] = x.patient_id.map(pur)
    n_all = len(x); x = x[x.purity.notna()]
    x["tert"] = np.where(x.purity <= cut[0], 0, np.where(x.purity <= cut[1], 1, 2))
    dsc = x[x.cat.isin(["only_EAF", "only_other"])].copy(); dsc["win"] = (dsc.cat == "only_EAF").astype(int)
    for t in (0, 1, 2):
        z = dsc[dsc.tert == t]; b, c = (z.win == 1).sum(), (z.win == 0).sum()
        H3.append(dict(other=other, tertile=["low", "mid", "high"][t], purity_range=f"{[pp.min(), cut[0], cut[1]][t]:.2f}-{[cut[0], cut[1], pp.max()][t]:.2f}",
                       n_pairs=int((x.tert == t).sum()), only_EAF=int(b), only_other=int(c), EAF_win_frac=b / max(1, b + c), mcnemar_p=mcnemar_exact(b, c)))
    import statsmodels.api as sm
    def slope(df):
        return sm.Logit(df.win.values, sm.add_constant(df.tert.values.astype(float))).fit(disp=0).params[1]
    s0 = slope(dsc)
    up = dsc.patient_id.unique(); idx = dsc.groupby("patient_id").indices
    bb = []
    for _ in range(NB):
        sel = np.concatenate([idx[u] for u in RNG.choice(up, len(up))])
        try: bb.append(slope(dsc.iloc[sel]))
        except Exception: pass
    bb = np.array(bb)
    p_boot = min(1, 2 * min((bb <= 0).mean(), (bb >= 0).mean()))
    H3.append(dict(other=other, tertile="trend_logit_slope_per_tertile", n_pairs=n_all, only_EAF=len(dsc), EAF_win_frac=s0,
                   mcnemar_p=p_boot, purity_range=f"CI [{np.percentile(bb, 2.5):.3f},{np.percentile(bb, 97.5):.3f}]; slides with purity {len(x)}/{n_all}"))
H3 = pd.DataFrame(H3); H3.to_csv(f"{OUT}/h3_purity_tertiles.csv", index=False)
print(H3.to_string())
x = H3[(H3.other == "EAGLE_k25") & H3.tertile.isin(["low", "mid", "high"])]
fig, ax = plt.subplots(figsize=(4, 3.2))
n = x.only_EAF + x.only_other
lo = [stats.beta.ppf(0.025, a, b + 1) if a else 0 for a, b in zip(x.only_EAF, x.only_other)]
hi = [stats.beta.ppf(0.975, a + 1, b) for a, b in zip(x.only_EAF, x.only_other)]
ax.errorbar(range(3), x.EAF_win_frac, yerr=[x.EAF_win_frac - lo, np.array(hi) - x.EAF_win_frac], fmt="o", c="k", capsize=3)
ax.axhline(0.5, c="grey", lw=0.6)
ax.set_xticks(range(3)); ax.set_xticklabels([f"{t}\n{r}\n(n={k})" for t, r, k in zip(x.tertile, x.purity_range, n)], fontsize=7)
ax.set_ylabel("EAF win fraction of discordant\n(vs EAGLE k25)"); ax.set_xlabel("ABSOLUTE purity tertile")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_h3_purity_tertiles.png", dpi=200); plt.close(fig)
print("DONE")
