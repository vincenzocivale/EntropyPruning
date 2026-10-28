"""Embedding fidelity between Full and pruned embeddings (roadmap item 1.8).

CPU-only, analysis-only, single process. Reads existing caches (read-only):
  tile level : $EAF_WSI_ROOT/caches/tile_eaf/<ds>/{conch_v15, conch_v15__pruned_src02_keep15}/<slide>.npyd/tile_embeddings.npy
  slide level: $EAF_WSI_ROOT/caches/wsi_eaf/<ds>/<arm>/[<cohort>/]<slide>.npyd/slide_embedding.npy  (Full = arm `titan`)
Outputs: $EAF_WSI_ROOT/results/analysis/embedding_fidelity/{*.csv, report.md, *.png}

Metrics
  * cosine(Full, arm) per tile / per slide (only when both live in the same space: TITAN readouts, or CONCH tiles).
  * linear CKA (feature-space formula, centered) -- valid across spaces/dims (used for EAGLE meanpool arms).
  * mutual-kNN overlap (k=10, cosine) between the two slide-embedding sets.
  * Slide level: bootstrap 95% CI over patients (TCGA: first 12 chars of slide id; else slide), 1000 reps (cosine) / 200 reps (CKA, float32).
Tile subsample: fixed seed, <=200 tiles/slide, <=300 slides/dataset (random slide order, seed 0).
"""
import os, glob, re, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("EAF_WSI_ROOT", "/data2/home/vcivale/data/WSI")
TILE = f"{ROOT}/caches/tile_eaf"
WSI = f"{ROOT}/caches/wsi_eaf"
OUT = f"{ROOT}/results/analysis/embedding_fidelity"
os.makedirs(OUT, exist_ok=True)
NBOOT, NBOOT_CKA, TPS, MAXS, KNN = 1000, 200, 200, 300, 10

def log(*a):
    print(*a, flush=True)

def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

def lin_cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    num = np.linalg.norm(Y.T @ X) ** 2
    return float(num / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))

def mknn(X, Y, k=KNN):
    def nn(Z):
        Z = l2n(Z); S = Z @ Z.T; np.fill_diagonal(S, -np.inf)
        return np.argpartition(-S, k, axis=1)[:, :k]
    a, b = nn(X), nn(Y)
    return float(np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(X))]))

# ---------------- tile level ----------------
def tile_level():
    rows, per = [], []
    for ds in sorted(os.listdir(TILE)):
        F, P = f"{TILE}/{ds}/conch_v15", f"{TILE}/{ds}/conch_v15__pruned_src02_keep15"
        if not (os.path.isdir(F) and os.path.isdir(P)): continue
        common = sorted({s for s in os.listdir(F) if s.endswith(".npyd")} & {s for s in os.listdir(P) if s.endswith(".npyd")})
        if len(common) < 10:
            log("tile: skip", ds, len(common)); continue
        rng = np.random.default_rng(0)
        sel = rng.permutation(common)[:MAXS]
        Xs, Ys, cos_all = [], [], []
        for s in sel:
            try:
                a = np.load(f"{F}/{s}/tile_embeddings.npy", mmap_mode="r")
                b = np.load(f"{P}/{s}/tile_embeddings.npy", mmap_mode="r")
                ca = np.load(f"{F}/{s}/coords.npy"); cb = np.load(f"{P}/{s}/coords.npy")
            except Exception as e:
                log("tile: err", ds, s, e); continue
            if a.shape != b.shape or not np.array_equal(ca, cb):
                log("tile: mismatch", ds, s); continue
            idx = np.sort(rng.choice(len(a), min(TPS, len(a)), replace=False))
            x = np.asarray(a[idx], np.float32); y = np.asarray(b[idx], np.float32)
            c = np.sum(l2n(x) * l2n(y), 1)
            cos_all.append(c); Xs.append(x); Ys.append(y)
            per.append(dict(dataset=ds, slide_id=s[:-5], n_tiles=len(a), cos_mean=c.mean(), cos_p05=np.quantile(c, .05)))
        X, Y, C = np.concatenate(Xs), np.concatenate(Ys), np.concatenate(cos_all)
        rows.append(dict(dataset=ds, arm="TileEAF_src02_keep15 (distilled)", n_slides=len(Xs), n_tiles=len(C),
                         cos_mean=C.mean(), cos_median=np.median(C), cos_p05=np.quantile(C, .05), cos_p95=np.quantile(C, .95),
                         frac_cos_gt_0p9=(C > 0.9).mean(), linear_cka=lin_cka(X, Y)))
        np.save(f"{OUT}/_tile_cos_{ds}.npy", C.astype(np.float32))
        log("tile", rows[-1])
    pd.DataFrame(rows).to_csv(f"{OUT}/tile_fidelity_summary.csv", index=False)
    pd.DataFrame(per).to_csv(f"{OUT}/tile_fidelity_per_slide.csv", index=False)
    return pd.DataFrame(rows)

# ---------------- slide level ----------------
BENCH = {"TCGA": ["tcga_v1"], "CPTAC": ["cptac_v1", "cptac_v1_ext"], "SURGEN": ["surgen_v1"],
         "Valentino-BRAF": ["valentino_braf_v1"],
         "PathoBench": ["bracs_v1", "mut_het_rcc_v1", "ucla_lung_v1", "valentino_v1"]}

def load_arm(ds, arm):
    d = {}
    for f in glob.glob(f"{WSI}/{ds}/{arm}/*.npyd/slide_embedding.npy") + glob.glob(f"{WSI}/{ds}/{arm}/*/*.npyd/slide_embedding.npy"):
        sid = os.path.basename(os.path.dirname(f))[:-5]
        d[sid] = np.asarray(np.load(f), np.float32).reshape(-1)
    return d

def arm_label(a):
    if a == "src01_keep15": return "Tile+WSI-EAF (src01_keep15)"
    m = re.match(r"bl__eagle__k(\d+)_virchow2(eaf)?__(none|tile)__meanpool", a)
    if m: return f"EAGLE{'+TileEAF(V2)' if m.group(2) else ''} k{m.group(1)} [Virchow2 meanpool]"
    return a

def patient(sid):
    return sid[:12] if sid.startswith("TCGA-") else sid

def boot(pids, vals, X=None, Y=None, rng=None):
    up = np.unique(pids); idx = {p: np.where(pids == p)[0] for p in up}
    cs, ks = [], []
    for _ in range(NBOOT):
        s = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
        if vals is not None: cs.append(vals[s].mean())
        if X is not None and len(ks) < NBOOT_CKA: ks.append(lin_cka(X[s], Y[s]))
    f = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5)) if v else (np.nan, np.nan)
    return f(cs), f(ks)

def slide_level():
    rows, per = [], []
    rng = np.random.default_rng(0)
    for bench, dss in BENCH.items():
        for ds in dss:
            if not os.path.isdir(f"{WSI}/{ds}/titan"): continue
            full = load_arm(ds, "titan")
            arms = sorted(a for a in os.listdir(f"{WSI}/{ds}") if a not in ("titan", "titan_flat") and os.path.isdir(f"{WSI}/{ds}/{a}"))
            arms = [a for a in arms if a == "src01_keep15" or a.startswith("bl__")]
            for a in arms:
                emb = load_arm(ds, a)
                ids = sorted(set(full) & set(emb))
                if len(ids) < 20: log("slide: skip", ds, a, len(ids)); continue
                X = np.stack([full[i] for i in ids]); Y = np.stack([emb[i] for i in ids])
                same = X.shape[1] == Y.shape[1] and not a.endswith("meanpool")
                cos = np.sum(l2n(X) * l2n(Y), 1) if same else None
                pids = np.array([patient(i) for i in ids])
                # NOTE: bootstrap of CKA is 1000 x (n x d) products; cheap at d=768-1280
                (clo, chi), (klo, khi) = boot(pids, cos, X, Y, rng)
                # cosine to a *different* slide's Full embedding (chance-level reference)
                r = dict(benchmark=bench, dataset=ds, arm=a, label=arm_label(a), n_slides=len(ids), n_patients=len(np.unique(pids)),
                         same_space=same, cos_mean=np.nan if cos is None else cos.mean(), cos_lo=clo, cos_hi=chi,
                         cos_median=np.nan if cos is None else np.median(cos),
                         linear_cka=lin_cka(X, Y), cka_lo=klo, cka_hi=khi, mutual_knn10=mknn(X, Y))
                rows.append(r); log("slide", bench, ds, a, len(ids), r["cos_mean"], r["linear_cka"])
                if cos is not None and a in ("src01_keep15",) or (cos is not None and "eagle" in a):
                    for i, c in zip(ids, cos): per.append(dict(benchmark=bench, dataset=ds, arm=a, slide_id=i, cos=c))
            # Full vs shuffled Full (null reference for cosine)
            ids = sorted(full); X = np.stack([full[i] for i in ids])
            perm = rng.permutation(len(ids))
            rows.append(dict(benchmark=bench, dataset=ds, arm="_null_full_vs_other_slide", label="Full vs random other slide (null)",
                             n_slides=len(ids), same_space=True, cos_mean=np.sum(l2n(X) * l2n(X[perm]), 1).mean()))
    df = pd.DataFrame(rows); df.to_csv(f"{OUT}/slide_fidelity_by_dataset.csv", index=False)
    pd.DataFrame(per).to_csv(f"{OUT}/slide_cos_per_slide.csv", index=False)
    return df, pd.DataFrame(per)

def pooled_bench(df):
    # per-benchmark pooled (slide-weighted mean across datasets of that benchmark)
    d = df[~df.arm.str.startswith("_null")]
    g = d.groupby(["benchmark", "arm", "label"]).apply(lambda x: pd.Series(dict(
        n_slides=x.n_slides.sum(), cos_mean=np.average(x.cos_mean, weights=x.n_slides) if x.cos_mean.notna().all() else np.nan,
        linear_cka=np.average(x.linear_cka, weights=x.n_slides), mutual_knn10=np.average(x.mutual_knn10, weights=x.n_slides)))).reset_index()
    g.to_csv(f"{OUT}/slide_fidelity_by_benchmark.csv", index=False)
    return g

def discordance(per):
    f = f"{ROOT}/results/analysis/eagle_eaf_discordance/per_slide_discordance.csv"
    if not os.path.exists(f) or per.empty: return None
    d = pd.read_csv(f)
    d = d[d.other == "Full"].copy()
    d["abs_dscore"] = (d.y_score - d.s_o).abs()
    d["flip"] = d.cat.isin(["ref_only", "other_only"]) if "cat" in d else np.nan
    log("discordance cats", d.cat.unique()[:10])
    g = d.groupby(["benchmark", "slide_id"]).agg(abs_dscore=("abs_dscore", "mean"), n_tasks=("task", "nunique"),
                                                   frac_disagree=("cat", lambda c: np.mean([("only" in str(x)) for x in c]))).reset_index()
    p = per[per.arm == "src01_keep15"][["slide_id", "cos"]].drop_duplicates("slide_id")
    m = g.merge(p, on="slide_id")
    from scipy.stats import spearmanr
    out = []
    for b, x in m.groupby("benchmark"):
        if len(x) < 20: continue
        r1 = spearmanr(x.cos, x.abs_dscore); r2 = spearmanr(x.cos, x.frac_disagree)
        q = pd.qcut(x.cos, 4, labels=False, duplicates="drop")
        out.append(dict(benchmark=b, n_slides=len(x), spearman_cos_vs_absdscore=r1[0], p1=r1[1], spearman_cos_vs_fracdisagree=r2[0], p2=r2[1],
                        frac_disagree_lowest_cos_quartile=x.frac_disagree[q == 0].mean(), frac_disagree_highest_cos_quartile=x.frac_disagree[q == q.max()].mean()))
    o = pd.DataFrame(out); o.to_csv(f"{OUT}/cos_vs_discordance.csv", index=False)
    m.to_csv(f"{OUT}/cos_vs_discordance_per_slide.csv", index=False)
    return o, m

def figs(tile, sdf):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ds = list(tile.dataset)
    data = [np.load(f"{OUT}/_tile_cos_{d}.npy") for d in ds]
    ax[0].violinplot(data, showmedians=True); ax[0].set_xticks(range(1, len(ds) + 1)); ax[0].set_xticklabels([d.replace("_v1", "") for d in ds], rotation=45, ha="right")
    ax[0].set_ylabel("cosine(Full, Tile-EAF) per tile"); ax[0].set_title("Tile level (CONCH v1.5)")
    for i, c in enumerate(tile.linear_cka): ax[0].text(i + 1, 1.0, f"{c:.2f}", ha="center", fontsize=7)
    d = sdf[(sdf.dataset.isin(["valentino_v1", "bracs_v1", "mut_het_rcc_v1", "ucla_lung_v1"])) & ~sdf.arm.str.startswith("_null")]
    g = d.groupby("arm").agg(cka=("linear_cka", "mean")).sort_values("cka")
    ax[1].barh(range(len(g)), g.cka, color=["C3" if a == "src01_keep15" else ("C1" if "eagle" in a else "0.6") for a in g.index])
    ax[1].set_yticks(range(len(g))); ax[1].set_yticklabels(g.index, fontsize=5); ax[1].set_xlabel("linear CKA vs Full TITAN (mean over 4 PathoBench sets)")
    ax[1].set_title("Slide level (PathoBench)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_fidelity_overview.png", dpi=160); plt.close(fig)
    # fig 2: main arms per benchmark
    keys = ["src01_keep15", "bl__eagle__k100_virchow2__none__meanpool", "bl__eagle__k100_virchow2eaf__tile__meanpool"]
    b = sdf[sdf.arm.isin(keys)]
    fig, ax = plt.subplots(figsize=(8, 3.5)); w = 0.25
    dss = list(dict.fromkeys(b.dataset))
    for j, k in enumerate(keys):
        x = b[b.arm == k].set_index("dataset").reindex(dss)
        ax.bar(np.arange(len(dss)) + (j - 1) * w, x.linear_cka, w, yerr=[x.linear_cka - x.cka_lo, x.cka_hi - x.linear_cka], label=arm_label(k), capsize=2)
    ax.set_xticks(range(len(dss))); ax.set_xticklabels(dss, rotation=30, ha="right", fontsize=8); ax.set_ylabel("linear CKA vs Full TITAN"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_slide_cka_main_arms.png", dpi=160); plt.close(fig)

if __name__ == "__main__":
    tile = pd.read_csv(f"{OUT}/tile_fidelity_summary.csv") if os.path.exists(f"{OUT}/tile_fidelity_summary.csv") else tile_level()
    sdf, per = slide_level()
    g = pooled_bench(sdf)
    disc = discordance(per)
    figs(tile, sdf)
    log("done")
