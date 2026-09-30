#!/usr/bin/env python
"""Build the PathoBench panel main tables + figures (Full vs EAF) from a VALID
`pathobench_panel_v1` run directory.

Descriptive only. Results are grouped by FAMILY (morphology, molecular,
progression_outcome, survival); there is never a flat all-task macro. Per-family macro
rows cover PRIMARY tasks only (mean of Delta, no p-values); tasks are not exchangeable and
families differ in task type and N. Delta = EAF - Full. For IBS lower is better, so a
negative Delta IBS favours EAF. Multiclass tasks show macro-AUROC in the AUROC columns
(marked *) and no AUPRC. secondary_low_power rows carry a dagger.

Exit codes: 0 ok, 2 refused (not complete / audit_ok false / patient_pairing_ok false /
official_split_ok false).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "scripts" / "evaluation"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.wsi_pipeline.tcga_run_registry import (  # noqa: E402
    COMPLETE_NAME, classify_run, latest_complete_run,
)
# reuse formatting/escaping/figure helpers (read-only import)
from make_survival_main_table import (  # noqa: E402
    DAGGER, INK, MUTED, _delta_ci, _f, _int, _save, _sf, _style, tex_escape,
)

DEFAULT_SUBPATH = Path("results/wsi_evaluation/pathobench_panel/pathobench_panel_v1")
PRIMARY, LOW = "primary", "secondary_low_power"
FAMILIES = ("morphology", "molecular", "progression_outcome", "survival")
FAMILY_COLOR = {"morphology": "#0072B2", "molecular": "#D55E00",  # Okabe-Ito
                "progression_outcome": "#009E73", "survival": "#CC79A7"}
MACRO_LABEL = "macro-average over primary tasks (descriptive)"
MC_MARK = "*"
VALIDATION_FLAGS = ("metrics_validated",)
ALL_FLAGS = ("audit_ok", "patient_pairing_ok", "official_split_ok", "metrics_validated")
CLS_COLS = ["Family", "Dataset", "Task", "Type", "N test cases", "Class/event counts",
            "Full AUROC", "EAF AUROC", "ΔAUROC [95% CI]",
            "Full AUPRC", "EAF AUPRC", "ΔAUPRC [95% CI]"]
SURV_COLS = ["Family", "Dataset", "Task", "Type", "N test cases", "Class/event counts",
             "Full Uno C", "EAF Uno C", "ΔUno C [95% CI]",
             "Full Harrell C", "EAF Harrell C", "Full IBS", "EAF IBS"]
SEC_COLS = ["Family", "Dataset", "Task", "Type", "N test cases",
            "Full bal. acc.", "EAF bal. acc.", "Δbal. acc. [95% CI]",
            "Full macro-F1", "EAF macro-F1", "Δmacro-F1 [95% CI]"]
ALL_COLS = CLS_COLS + [c for c in SURV_COLS if c not in CLS_COLS]


def default_root() -> Path:
    return Path(os.environ["EAF_WSI_ROOT"]) / DEFAULT_SUBPATH


# ---------------------------------------------------------------- run validation
def read_flags(run_dir: Path) -> dict:
    try:
        data = json.loads((Path(run_dir) / COMPLETE_NAME).read_text())
    except Exception:  # noqa: BLE001
        data = {}
    return {k: data.get(k) for k in ALL_FLAGS}


def check_run(run_dir: Path):
    """Return (ok, message, flags). Refuse on status/audit_ok/pairing/official_split."""
    info = classify_run(run_dir)
    flags = read_flags(run_dir)
    if not info.valid:
        return False, f"refusing {info.name}: status={info.status} {info.reason}", flags
    for k in ("patient_pairing_ok", "official_split_ok"):
        if flags[k] is False:
            return False, f"refusing {info.name}: {k} is false", flags
    return True, "", flags


def warnings_for(flags: dict) -> list[str]:
    out = []
    for k in ("patient_pairing_ok", "official_split_ok"):
        if flags.get(k) is None:
            out.append(f"{k} is missing/null in RUN_COMPLETE.json")
    for k in VALIDATION_FLAGS:
        if flags.get(k) is not True:
            out.append(f"{k}={flags.get(k)!r} (NOT confirmed true): metrics are UNVALIDATED, "
                       "do not treat these tables as final")
    return out


# ---------------------------------------------------------------- data
def _read_optional(run_dir: Path, name: str) -> pd.DataFrame:
    p = Path(run_dir) / name
    if not p.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def load_paired(run_dir: Path) -> pd.DataFrame:
    p = pd.read_csv(Path(run_dir) / "paired_deltas.csv")
    for c in ("dataset", "task", "family", "task_type"):
        p[c] = p[c].astype(str)
    # the evaluator writes 'binary_classification'/'multiclass_classification' and 'macro_auroc_ovr'
    p["task_type"] = p["task_type"].str.replace("_classification", "", regex=False)
    if "metric" in p:
        p["metric"] = p["metric"].replace({"macro_auroc_ovr": "macro_auroc"})
    if "eligibility" in p:
        p = p[p["eligibility"].isin([PRIMARY, LOW])]
    else:
        p = p.assign(eligibility=PRIMARY)
    return p


def load_counts(run_dir: Path) -> dict:
    tr = _read_optional(run_dir, "task_results.csv")
    if tr.empty or "class_or_event_counts" not in tr:
        return {}
    out = {}
    for r in tr.itertuples():
        v = r.class_or_event_counts
        if not pd.isna(v):
            out.setdefault((str(r.dataset), str(r.task)), str(v))
    return out


def _fam_order(f):
    return FAMILIES.index(f) if f in FAMILIES else len(FAMILIES)


def _wide(paired: pd.DataFrame) -> dict:
    out: dict = {}
    for (d, t), g in paired.groupby(["dataset", "task"], sort=True):
        w = {r["metric"]: r for _, r in g.iterrows()}
        w["_meta"] = g.iloc[0]
        out[(d, t)] = w
    return out


def _order(wide):
    return sorted(wide, key=lambda k: (_fam_order(wide[k]["_meta"]["family"]),
                                       wide[k]["_meta"]["family"],
                                       wide[k]["_meta"]["eligibility"] == LOW, k))


def _m(w, metric, col):
    return w[metric][col] if metric in w else float("nan")


def _is_surv(meta) -> bool:
    return meta["task_type"] == "survival"


def headline(paired: pd.DataFrame) -> pd.DataFrame:
    """One row per task: AUROC (binary), macro-AUROC (multiclass) or Uno C (survival)."""
    rows = []
    for (d, t), w in _wide(paired).items():
        m = w["_meta"]
        key = "uno_c" if _is_surv(m) else ("macro_auroc" if m["task_type"] == "multiclass" else "auroc")
        if key not in w:
            continue
        r = w[key]
        rows.append(dict(dataset=d, task=t, family=m["family"], task_type=m["task_type"],
                         eligibility=m["eligibility"], metric=key, mean_full=r["mean_full"],
                         mean_eaf=r["mean_eaf"], delta=r["delta"], ci_low=r["ci_low"],
                         ci_high=r["ci_high"], n=m.get("n_test_cases")))
    return pd.DataFrame(rows, columns=["dataset", "task", "family", "task_type", "eligibility", "metric",
                                       "mean_full", "mean_eaf", "delta", "ci_low", "ci_high", "n"])


# ---------------------------------------------------------------- table building
def _label(t, low):
    return f"{t}{DAGGER if low else ''}"


def _cls_row(k, w, counts):
    m = w["_meta"]
    low = m["eligibility"] == LOW
    mc = m["task_type"] == "multiclass"
    key = "macro_auroc" if mc else "auroc"
    mark = MC_MARK if mc else ""
    fa = lambda x: (_f(x) + mark) if not pd.isna(x) else ""
    row = {"Family": m["family"], "Dataset": k[0], "Task": _label(k[1], low),
           "Type": m["task_type"] + mark, "N test cases": _int(m.get("n_test_cases")),
           "Class/event counts": counts.get(k, ""),
           "Full AUROC": fa(_m(w, key, "mean_full")), "EAF AUROC": fa(_m(w, key, "mean_eaf")),
           "ΔAUROC [95% CI]": _delta_ci(_m(w, key, "delta"), _m(w, key, "ci_low"), _m(w, key, "ci_high"))}
    if mc:
        row.update({"Full AUPRC": "—", "EAF AUPRC": "—", "ΔAUPRC [95% CI]": "—"})
    else:
        row.update({"Full AUPRC": _f(_m(w, "auprc", "mean_full")), "EAF AUPRC": _f(_m(w, "auprc", "mean_eaf")),
                    "ΔAUPRC [95% CI]": _delta_ci(_m(w, "auprc", "delta"), _m(w, "auprc", "ci_low"),
                                                 _m(w, "auprc", "ci_high"))})
    return row, low


def _surv_row(k, w, counts):
    m = w["_meta"]
    low = m["eligibility"] == LOW
    return {"Family": m["family"], "Dataset": k[0], "Task": _label(k[1], low), "Type": "survival",
            "N test cases": _int(m.get("n_test_cases")), "Class/event counts": counts.get(k, ""),
            "Full Uno C": _f(_m(w, "uno_c", "mean_full")), "EAF Uno C": _f(_m(w, "uno_c", "mean_eaf")),
            "ΔUno C [95% CI]": _delta_ci(_m(w, "uno_c", "delta"), _m(w, "uno_c", "ci_low"),
                                         _m(w, "uno_c", "ci_high")),
            "Full Harrell C": _f(_m(w, "harrell_c", "mean_full")),
            "EAF Harrell C": _f(_m(w, "harrell_c", "mean_eaf")),
            "Full IBS": _f(_m(w, "ibs", "mean_full")), "EAF IBS": _f(_m(w, "ibs", "mean_eaf"))}, low


def _mean(vals):
    v = [x for x in vals if not pd.isna(x)]
    return sum(v) / len(v) if v else float("nan")


def build_table(paired: pd.DataFrame, counts: dict, survival: bool):
    """Returns (df with `_kind` in {row, macro}, has_dagger, has_multiclass)."""
    cols = SURV_COLS if survival else CLS_COLS
    wide = _wide(paired)
    keys = [k for k in _order(wide) if _is_surv(wide[k]["_meta"]) == survival]
    rows, dag, mcflag = [], False, False
    fams = []
    for k in keys:
        f = wide[k]["_meta"]["family"]
        if f not in fams:
            fams.append(f)
    for f in fams:
        fk = [k for k in keys if wide[k]["_meta"]["family"] == f]
        for k in fk:
            r, low = (_surv_row if survival else _cls_row)(k, wide[k], counts)
            dag |= low
            mcflag |= wide[k]["_meta"]["task_type"] == "multiclass"
            rows.append({**r, "_kind": "row"})
        prim = [k for k in fk if wide[k]["_meta"]["eligibility"] == PRIMARY]
        macro = {c: "" for c in cols}
        macro["Family"] = f
        macro["Task"] = f"{MACRO_LABEL}, n={len(prim)}"
        if survival:
            macro.update({"Full Uno C": _f(_mean(_m(wide[k], "uno_c", "mean_full") for k in prim)),
                          "EAF Uno C": _f(_mean(_m(wide[k], "uno_c", "mean_eaf") for k in prim)),
                          "ΔUno C [95% CI]": _sf(_mean(_m(wide[k], "uno_c", "delta") for k in prim))})
        else:
            ak = lambda k: "macro_auroc" if wide[k]["_meta"]["task_type"] == "multiclass" else "auroc"
            bin_prim = [k for k in prim if wide[k]["_meta"]["task_type"] != "multiclass"]
            macro.update({"Full AUROC": _f(_mean(_m(wide[k], ak(k), "mean_full") for k in prim)),
                          "EAF AUROC": _f(_mean(_m(wide[k], ak(k), "mean_eaf") for k in prim)),
                          "ΔAUROC [95% CI]": _sf(_mean(_m(wide[k], ak(k), "delta") for k in prim)),
                          "Full AUPRC": _f(_mean(_m(wide[k], "auprc", "mean_full") for k in bin_prim)),
                          "EAF AUPRC": _f(_mean(_m(wide[k], "auprc", "mean_eaf") for k in bin_prim)),
                          "ΔAUPRC [95% CI]": _sf(_mean(_m(wide[k], "auprc", "delta") for k in bin_prim))})
        rows.append({**macro, "_kind": "macro"})
    return pd.DataFrame(rows, columns=cols + ["_kind"]), dag, mcflag


def build_secondary(paired: pd.DataFrame) -> pd.DataFrame:
    wide = _wide(paired)
    rows = []
    for k in _order(wide):
        m = wide[k]["_meta"]
        if _is_surv(m):
            continue
        low = m["eligibility"] == LOW
        g = lambda met, col: _m(wide[k], met, col)
        rows.append({"Family": m["family"], "Dataset": k[0], "Task": _label(k[1], low),
                     "Type": m["task_type"], "N test cases": _int(m.get("n_test_cases")),
                     "Full bal. acc.": _f(g("balanced_accuracy", "mean_full")),
                     "EAF bal. acc.": _f(g("balanced_accuracy", "mean_eaf")),
                     "Δbal. acc. [95% CI]": _delta_ci(g("balanced_accuracy", "delta"),
                                                      g("balanced_accuracy", "ci_low"),
                                                      g("balanced_accuracy", "ci_high")),
                     "Full macro-F1": _f(g("macro_f1", "mean_full")),
                     "EAF macro-F1": _f(g("macro_f1", "mean_eaf")),
                     "Δmacro-F1 [95% CI]": _delta_ci(g("macro_f1", "delta"), g("macro_f1", "ci_low"),
                                                     g("macro_f1", "ci_high"))})
    return pd.DataFrame(rows, columns=SEC_COLS)


def stack(cls: pd.DataFrame, surv: pd.DataFrame) -> pd.DataFrame:
    parts = [d.reindex(columns=ALL_COLS + ["_kind"]).fillna("") for d in (cls, surv) if len(d)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=ALL_COLS + ["_kind"])


# ---------------------------------------------------------------- footnotes
def exclusion_note(run_dir: Path):
    df = _read_optional(run_dir, "exclusions.csv")
    if df.empty:
        return None
    parts = [f"{r.get('dataset', '')}/{r.get('task', '')} ({r.get('reason', '')})" for _, r in df.iterrows()]
    return "Excluded: " + "; ".join(parts) + "."


def footnotes(run_dir: Path, flags: dict, dagger=True, multiclass=True, survival=True,
              macro=True) -> list[str]:
    n = []
    if dagger:
        n.append(f"{DAGGER} secondary, low-power task (excluded from the family macro row).")
    if multiclass:
        n.append(f"{MC_MARK} multiclass task: macro-AUROC is shown in the AUROC columns; AUPRC is not "
                 "defined (—).")
    n.append("Delta = EAF - Full; 95% CI from the paired bootstrap in paired_deltas.csv. "
             "AUROC, AUPRC, Uno C, Harrell C, balanced accuracy, macro-F1: higher is better.")
    if survival:
        n.append("IBS (integrated Brier score): lower is better; a negative Δ IBS favours EAF.")
    if macro:
        n.append("Family macro rows are descriptive: unweighted mean of Δ over PRIMARY tasks within one "
                 "family; no p-values. Tasks are not exchangeable and families differ in task type and N, "
                 "so there is no all-task average.")
    n.append("Run checks: " + ", ".join(f"{k}={flags.get(k)}" for k in ALL_FLAGS) + ".")
    ex = exclusion_note(run_dir)
    if ex:
        n.append(ex)
    return n


# ---------------------------------------------------------------- renderers
def _cols(df):
    return [c for c in df.columns if c != "_kind"]


def to_markdown(df: pd.DataFrame, notes: list[str] | None = None) -> str:
    cols = _cols(df)
    esc = lambda s: str(s).replace("|", "\\|")
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [esc(r[c]) for c in cols]
        if "_kind" in df and r["_kind"] == "macro":
            cells = [f"*{c}*" if c else c for c in cells]
        lines.append("| " + " | ".join(cells) + " |")
    txt = "\n".join(lines) + "\n"
    if notes:
        txt += "\n" + "\n".join(f"- {n}" for n in notes) + "\n"
    return txt


def to_latex(df: pd.DataFrame, notes: list[str] | None = None) -> str:
    cols = _cols(df)
    out = [r"\begin{tabular}{" + "lll" + "r" * (len(cols) - 3) + "}", r"\toprule",
           " & ".join(tex_escape(c) for c in cols) + r" \\", r"\midrule"]
    prev = None
    for _, r in df.iterrows():
        if prev is not None and r[cols[0]] != prev:
            out.append(r"\midrule")
        prev = r[cols[0]]
        out.append(" & ".join(tex_escape(r[c]) for c in cols) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", ""]
    for nt in notes or []:
        out.append(r"{\footnotesize\raggedright " + tex_escape(nt) + r"\par}")
    return "\n".join(out) + "\n"


def _fmt_summary(fs: pd.DataFrame) -> pd.DataFrame:
    out = fs.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    return out.fillna("")


def write_tables(run_dir, out: Path, paired, counts, flags):
    cls, d1, mc = build_table(paired, counts, False)
    surv, d2, _ = build_table(paired, counts, True)
    dag = d1 or d2
    notes = footnotes(run_dir, flags, dag, mc, len(surv) > 0, True)
    stack(cls, surv).drop(columns="_kind").to_csv(out / "main_table.csv", index=False)
    md, tex = [], []
    if len(cls):
        n1 = footnotes(run_dir, flags, d1, mc, False, True)
        md.append("### Classification families\n\n" + to_markdown(cls))
        tex.append(to_latex(cls))
    if len(surv):
        md.append("### Survival family\n\n" + to_markdown(surv))
        tex.append(to_latex(surv))
    (out / "main_table.md").write_text("\n".join(md) + "\n" + "\n".join(f"- {n}" for n in notes) + "\n")
    (out / "main_table.tex").write_text(
        "\n\\medskip\n".join(tex) + "\n" + "\n".join(
            r"{\footnotesize\raggedright " + tex_escape(n) + r"\par}" for n in notes) + "\n")
    sec = build_secondary(paired)
    sec.to_csv(out / "main_table_secondary.csv", index=False)
    (out / "main_table_secondary.md").write_text(
        to_markdown(sec, footnotes(run_dir, flags, dag, False, False, False)))
    fs = _read_optional(run_dir, "family_summary.csv")
    if len(fs):
        f = _fmt_summary(fs)
        fn = footnotes(run_dir, flags, False, False, False, False)
        f.to_csv(out / "main_table_family_summary.csv", index=False)
        (out / "main_table_family_summary.md").write_text(to_markdown(f, fn))
        (out / "main_table_family_summary.tex").write_text(to_latex(f, fn))


# ---------------------------------------------------------------- figures
def _split(h: pd.DataFrame):
    return h[h["task_type"] != "survival"], h[h["task_type"] == "survival"]


def _family_legend(fig, fams, low=True):
    hs = [Line2D([], [], marker="o", color=FAMILY_COLOR.get(f, MUTED), ls="none", label=f) for f in fams]
    if low:
        hs.append(Line2D([], [], marker="o", color=MUTED, mfc="white", mew=1.5, ls="none",
                         label=f"{DAGGER} secondary low-power (hollow)"))
    fig.legend(handles=hs, loc="lower center", ncol=min(5, len(hs)), frameon=False,
               bbox_to_anchor=(0.5, -0.03))


def _sorted(g):
    g = g.copy()
    g["ordr"] = g["family"].map(_fam_order)
    g["lowp"] = g["eligibility"] == LOW
    return g.sort_values(["ordr", "family", "lowp", "dataset", "task"]).reset_index(drop=True)


def _ylabels(g):
    return [f"{r.dataset}/{r.task}{DAGGER if r.lowp else ''}{MC_MARK if r.task_type == 'multiclass' else ''}"
            for r in g.iloc[::-1].itertuples()]


def _panels(h, ncols=2):
    cls, surv = _split(h)
    return [(cls, "AUROC"), (surv, "Uno C")]


def fig_forest(h, figdir):
    if h.empty:
        return None
    _style()
    panels = [(g, n) for g, n in _panels(h) if len(g)]
    heights = [max(2.0, 0.3 * len(g) + 0.9) for g, _ in panels]
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.5, sum(heights) + 1.0),
                             gridspec_kw={"height_ratios": heights}, squeeze=False)
    for ax, (g, name) in zip(axes[:, 0], panels):
        g = _sorted(g)
        for i, r in g.iterrows():
            y = len(g) - 1 - i
            col = FAMILY_COLOR.get(r["family"], MUTED)
            if not (pd.isna(r["ci_low"]) or pd.isna(r["ci_high"])):
                ax.hlines(y, r["ci_low"], r["ci_high"], color=col, lw=1.6, zorder=2)
            ax.plot(r["delta"], y, marker="o", ms=6.5, color=col, ls="none", mew=1.6,
                    mfc="white" if r["lowp"] else col, zorder=3)
        ax.axvline(0, color=MUTED, lw=1, ls="--", zorder=1)
        ax.set_yticks(range(len(g)))
        ax.set_yticklabels(_ylabels(g), fontsize=7.5)
        ax.set_xlabel(f"Δ{name} (EAF - Full) [95% CI]; right of zero favours EAF")
        ax.grid(axis="x", color="#e5e5e5", lw=0.6, zorder=0)
        ax.set_title("Survival tasks" if name == "Uno C" else "Classification tasks (AUROC; macro-AUROC for "
                     f"multiclass {MC_MARK})", loc="left", fontsize=9.5)
    _family_legend(fig, [f for f in FAMILIES if f in set(h["family"])])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, figdir, "forest_delta_headline")
    return "forest_delta_headline"


def fig_scatter(h, figdir):
    if h.empty:
        return None
    _style()
    panels = [(g, n) for g, n in _panels(h) if len(g)]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 4.8), squeeze=False)
    for ax, (g, name) in zip(axes[0], panels):
        vals = pd.concat([g["mean_full"], g["mean_eaf"]]).dropna()
        lo, hi = max(0.0, vals.min() - 0.05), min(1.0, vals.max() + 0.05)
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--", zorder=1)
        for r in _sorted(g).itertuples():
            col = FAMILY_COLOR.get(r.family, MUTED)
            ax.plot(r.mean_full, r.mean_eaf, marker="o", ms=6.5, color=col, ls="none", mew=1.5,
                    mfc="white" if r.lowp else col, zorder=3)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel(f"Full {name}")
        ax.set_ylabel(f"EAF {name}")
        ax.grid(color="#e5e5e5", lw=0.6, zorder=0)
        ax.set_title(f"{name}: above the diagonal favours EAF", loc="left", fontsize=9)
    _family_legend(fig, [f for f in FAMILIES if f in set(h["family"])])
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, figdir, "scatter_full_vs_eaf")
    return "scatter_full_vs_eaf"


def fig_family(h, figdir):
    if h.empty:
        return None
    _style()
    panels = [(g, n) for g, n in _panels(h) if len(g)]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 3.6), squeeze=False)
    for ax, (g, name) in zip(axes[0], panels):
        fams = [f for f in FAMILIES if f in set(g["family"])] + sorted(set(g["family"]) - set(FAMILIES))
        for i, f in enumerate(fams):
            gf = g[g["family"] == f]
            prim = gf[gf["eligibility"] == PRIMARY]["delta"].dropna()
            col = FAMILY_COLOR.get(f, MUTED)
            for j, r in enumerate(gf.itertuples()):
                jit = (j - (len(gf) - 1) / 2) * 0.05
                ax.plot(r.delta, i + jit, marker="o", ms=5, color=col, alpha=0.8, ls="none",
                        mfc="white" if r.eligibility == LOW else col, mew=1.2, zorder=3)
            if len(prim):
                ax.plot([prim.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=2.2, zorder=4)
        ax.axvline(0, color=MUTED, lw=1, ls="--", zorder=1)
        ax.set_yticks(range(len(fams)))
        ax.set_yticklabels(fams)
        ax.invert_yaxis()
        ax.set_xlabel(f"Δ{name} (EAF - Full)")
        ax.grid(axis="x", color="#e5e5e5", lw=0.6, zorder=0)
        ax.set_title("Bar = mean Δ over primary tasks; dots = tasks (hollow = low-power)",
                     loc="left", fontsize=8)
    fig.tight_layout()
    _save(fig, figdir, "family_summary")
    return "family_summary"


def fig_retention(h, figdir):
    h = h.assign(ratio=h["mean_eaf"] / h["mean_full"]).dropna(subset=["ratio"])
    if h.empty:
        return None
    _style()
    types = [t for t in ("binary", "multiclass", "survival") if t in set(h["task_type"])]
    heights = [max(1.6, 0.28 * (h["task_type"] == t).sum() + 0.9) for t in types]
    fig, axes = plt.subplots(len(types), 1, figsize=(7.2, sum(heights) + 1.0),
                             gridspec_kw={"height_ratios": heights}, squeeze=False)
    for ax, t in zip(axes[:, 0], types):
        g = _sorted(h[h["task_type"] == t])
        for i, r in g.iterrows():
            y = len(g) - 1 - i
            col = FAMILY_COLOR.get(r["family"], MUTED)
            ax.plot(r["ratio"], y, marker="o", ms=6.5, color=col, ls="none", mew=1.6,
                    mfc="white" if r["lowp"] else col, zorder=3)
        ax.axvline(1, color=MUTED, lw=1, ls="--", zorder=1)
        ax.set_yticks(range(len(g)))
        ax.set_yticklabels(_ylabels(g), fontsize=7.5)
        ax.set_xlabel("Retention = EAF / Full " + ("Uno C" if t == "survival" else
                                                   "macro-AUROC" if t == "multiclass" else "AUROC"))
        ax.grid(axis="x", color="#e5e5e5", lw=0.6, zorder=0)
        ax.set_title(f"{t} tasks", loc="left", fontsize=9.5)
    _family_legend(fig, [f for f in FAMILIES if f in set(h["family"])])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, figdir, "performance_retention")
    return "performance_retention"


def make_figures(paired: pd.DataFrame, figdir: Path) -> list[str]:
    h = headline(paired)
    made = [fig_forest(h, figdir), fig_scatter(h, figdir), fig_family(h, figdir), fig_retention(h, figdir)]
    return [m for m in made if m]


# ---------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-dir", type=Path)
    g.add_argument("--latest", action="store_true")
    ap.add_argument("--representation")
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: the run dir")
    args = ap.parse_args(argv)

    if args.latest:
        info = latest_complete_run(args.root or default_root(), args.representation)
        if info is None:
            print("ERROR: no complete run with audit_ok=true found", file=sys.stderr)
            return 2
        run_dir = info.path
    else:
        run_dir = args.run_dir
    ok, msg, flags = check_run(run_dir)
    if not ok:
        print(f"ERROR: {msg}", file=sys.stderr)
        return 2
    for w in warnings_for(flags):
        print(f"WARNING: {w}", file=sys.stderr)
    print("run flags: " + json.dumps(flags))

    out = args.out_dir or Path(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    paired = load_paired(run_dir)
    write_tables(run_dir, out, paired, load_counts(run_dir), flags)
    figs = make_figures(paired, out / "figures")
    print(f"wrote pathobench tables + figures {figs} for {Path(run_dir).name} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
