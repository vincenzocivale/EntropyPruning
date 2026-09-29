#!/usr/bin/env python
"""Build the TCGA survival main tables + figures (Full vs EAF) from a VALID
`tcga_survival_v1` run directory.

Descriptive only. PFI (primary) and OS (secondary) are tabulated separately; there is
never a cross-endpoint average. Per-endpoint macro rows cover primary-eligible,
non-CRC cohorts only (mean Delta Uno C, no p-values). CRC (COAD+READ) rows overlap
COAD and READ and are shown in a separate secondary block. Secondary-low-power rows
carry a dagger. Delta = EAF - Full. For IBS lower is better, so a negative Delta IBS
favours EAF.

Exit codes: 0 ok, 2 refused (run not complete / audit_ok false / patient_pairing_ok false).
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline.tcga_run_registry import (  # noqa: E402
    COMPLETE_NAME, classify_run, latest_complete_run,
)

DEFAULT_SUBPATH = Path("results/wsi_evaluation/tcga_survival/tcga_survival_v1")
DAGGER = "†"
PRIMARY, LOW = "primary", "secondary_low_power"
MAIN_ENDPOINTS = ("PFI", "OS")
CRC_NAMES = {"CRC", "COAD+READ", "COADREAD", "COAD_READ", "COAD-READ"}
MACRO_LABEL = "macro-average (descriptive)"
CRC_BLOCK_LABEL = "CRC (COAD+READ) secondary block: overlaps COAD and READ, not in macro-average"
COLUMNS = ["Cohort", "Endpoint", "N patients", "Events",
           "Full Uno C", "EAF Uno C", "Δ Uno C [95% CI]",
           "Full Harrell C", "EAF Harrell C", "Full IBS", "EAF IBS"]
SEC_COLUMNS = ["Cohort", "Endpoint", "N patients", "Events",
               "Full Harrell C", "EAF Harrell C", "Δ Harrell C [95% CI]",
               "Full IBS", "EAF IBS", "Δ IBS [95% CI]"]
VALIDATION_FLAGS = ("survival_metrics_validated", "clinical_provenance_ok")
ENDPOINT_COLOR = {"PFI": "#0072B2", "OS": "#D55E00", "DSS": "#009E73"}  # Okabe-Ito
INK, MUTED = "#222222", "#666666"


def default_root() -> Path:
    return Path(os.environ["EAF_WSI_ROOT"]) / DEFAULT_SUBPATH


def is_crc(cohort) -> bool:
    return str(cohort).strip().upper() in CRC_NAMES


# ---------------------------------------------------------------- run validation
def read_flags(run_dir: Path) -> dict:
    try:
        data = json.loads((Path(run_dir) / COMPLETE_NAME).read_text())
    except Exception:  # noqa: BLE001
        data = {}
    keys = ("audit_ok", "patient_pairing_ok") + VALIDATION_FLAGS
    return {k: data.get(k) for k in keys}


def check_run(run_dir: Path):
    """Return (ok, message, flags). Refusal only for status/audit_ok/pairing failures."""
    info = classify_run(run_dir)
    flags = read_flags(run_dir)
    if not info.valid:
        return False, f"refusing {info.name}: status={info.status} {info.reason}", flags
    if flags["patient_pairing_ok"] is False:
        return False, f"refusing {info.name}: patient_pairing_ok is false", flags
    return True, "", flags


def warnings_for(flags: dict) -> list[str]:
    out = []
    if flags.get("patient_pairing_ok") is None:
        out.append("patient_pairing_ok is missing/null in RUN_COMPLETE.json")
    for k in VALIDATION_FLAGS:
        if flags.get(k) is not True:
            out.append(f"{k}={flags.get(k)!r} (NOT confirmed true)")
    return out


# ---------------------------------------------------------------- formatting
def _f(x, nd=3):
    return "" if pd.isna(x) else f"{x:.{nd}f}"


def _sf(x, nd=3):
    return "" if pd.isna(x) else f"{x:+.{nd}f}"


def _delta_ci(d, lo, hi):
    if pd.isna(d):
        return ""
    s = _sf(d)
    if pd.isna(lo) or pd.isna(hi):
        return s
    return f"{s} [{lo:+.3f}, {hi:+.3f}]"


def _int(x):
    return "" if pd.isna(x) else str(int(x))


# ---------------------------------------------------------------- table building
def load_paired(run_dir: Path) -> pd.DataFrame:
    p = pd.read_csv(Path(run_dir) / "paired_deltas.csv")
    p["cohort"] = p["cohort"].astype(str)
    p["endpoint"] = p["endpoint"].astype(str)
    if "eligibility" in p:
        p = p[p["eligibility"].isin([PRIMARY, LOW])]
    else:
        p = p.assign(eligibility=PRIMARY)
    return p


def _wide(paired: pd.DataFrame) -> dict:
    """{(cohort, endpoint): {metric: row, '_meta': row}}."""
    out: dict = {}
    for (c, e), g in paired.groupby(["cohort", "endpoint"], sort=True):
        d = {r["metric"]: r for _, r in g.iterrows()}
        d["_meta"] = g.iloc[0]
        out[(c, e)] = d
    return out


def _order(keys, wide):
    return sorted(keys, key=lambda k: (wide[k]["_meta"]["eligibility"] == LOW, k[0]))


def _mval(d, metric, col):
    return d[metric][col] if metric in d else float("nan")


def _row(cohort, endpoint, d, cols):
    m = d["_meta"]
    low = m["eligibility"] == LOW
    lab = f"{cohort}{DAGGER if low else ''}"
    if cols == "main":
        return {"Cohort": lab, "Endpoint": endpoint,
                "N patients": _int(m.get("n_patients")), "Events": _int(m.get("n_events")),
                "Full Uno C": _f(_mval(d, "uno_c", "mean_full")),
                "EAF Uno C": _f(_mval(d, "uno_c", "mean_eaf")),
                "Δ Uno C [95% CI]": _delta_ci(_mval(d, "uno_c", "delta_mean"),
                                              _mval(d, "uno_c", "ci_low"), _mval(d, "uno_c", "ci_high")),
                "Full Harrell C": _f(_mval(d, "harrell_c", "mean_full")),
                "EAF Harrell C": _f(_mval(d, "harrell_c", "mean_eaf")),
                "Full IBS": _f(_mval(d, "ibs", "mean_full")),
                "EAF IBS": _f(_mval(d, "ibs", "mean_eaf"))}, low
    return {"Cohort": lab, "Endpoint": endpoint,
            "N patients": _int(m.get("n_patients")), "Events": _int(m.get("n_events")),
            "Full Harrell C": _f(_mval(d, "harrell_c", "mean_full")),
            "EAF Harrell C": _f(_mval(d, "harrell_c", "mean_eaf")),
            "Δ Harrell C [95% CI]": _delta_ci(_mval(d, "harrell_c", "delta_mean"),
                                              _mval(d, "harrell_c", "ci_low"), _mval(d, "harrell_c", "ci_high")),
            "Full IBS": _f(_mval(d, "ibs", "mean_full")),
            "EAF IBS": _f(_mval(d, "ibs", "mean_eaf")),
            "Δ IBS [95% CI]": _delta_ci(_mval(d, "ibs", "delta_mean"),
                                        _mval(d, "ibs", "ci_low"), _mval(d, "ibs", "ci_high"))}, low


def build_table(paired: pd.DataFrame, endpoints, kind="main"):
    """Returns (df with a `_kind` column in {row, macro, block}, has_dagger)."""
    cols = COLUMNS if kind == "main" else SEC_COLUMNS
    wide = _wide(paired)
    rows, dag = [], False
    for ep in endpoints:
        keys = [k for k in wide if k[1] == ep]
        if not keys:
            continue
        noncrc = _order([k for k in keys if not is_crc(k[0])], wide)
        crc = _order([k for k in keys if is_crc(k[0])], wide)
        for k in noncrc:
            r, low = _row(k[0], ep, wide[k], kind)
            dag |= low
            rows.append({**r, "_kind": "row"})
        if kind == "main":
            prim = [k for k in noncrc if wide[k]["_meta"]["eligibility"] == PRIMARY]
            vals = lambda col: [_mval(wide[k], "uno_c", col) for k in prim
                                if not pd.isna(_mval(wide[k], "uno_c", col))]
            mean = lambda v: sum(v) / len(v) if v else float("nan")
            macro = {c: "" for c in cols}
            macro.update({"Cohort": f"{MACRO_LABEL}, n={len(prim)}", "Endpoint": ep,
                          "Full Uno C": _f(mean(vals("mean_full"))),
                          "EAF Uno C": _f(mean(vals("mean_eaf"))),
                          "Δ Uno C [95% CI]": _sf(mean(vals("delta_mean")))})
            rows.append({**macro, "_kind": "macro"})
        if crc:
            blank = {c: "" for c in cols}
            rows.append({**blank, "Cohort": f"{ep}: {CRC_BLOCK_LABEL}", "Endpoint": ep, "_kind": "block"})
            for k in crc:
                r, low = _row(k[0], ep, wide[k], kind)
                dag |= low
                rows.append({**r, "_kind": "row"})
    return pd.DataFrame(rows, columns=cols + ["_kind"]), dag


# ---------------------------------------------------------------- footnotes
def footnotes(run_dir: Path, has_dagger: bool, flags: dict, has_macro: bool = True) -> list[str]:
    notes = []
    if has_dagger:
        notes.append(f"{DAGGER} secondary, low-power cohort/endpoint (excluded from the macro-average).")
    notes.append("Delta = EAF - Full; 95% CI from the paired patient-level bootstrap in paired_deltas.csv. "
                 "Uno C and Harrell C: higher is better.")
    notes.append("IBS (integrated Brier score): lower is better; a negative Δ IBS favours EAF.")
    if has_macro:
        notes.append("Macro-average rows are descriptive: unweighted mean over primary-eligible, non-CRC "
                     "cohorts within a single endpoint (mean Δ Uno C only); no p-values, and no average "
                     "across endpoints.")
    notes.append("Run checks: " + ", ".join(f"{k}={flags.get(k)}" for k in
                 ("audit_ok", "patient_pairing_ok") + VALIDATION_FLAGS) + ".")
    ex = Path(run_dir) / "exclusions.csv"
    if ex.exists():
        try:
            df = pd.read_csv(ex)
        except pd.errors.EmptyDataError:
            df = pd.DataFrame()
        if len(df):
            parts = [f"{r.get('cohort', '')}/{r.get('endpoint', '')} ({r.get('reason', '')})"
                     for _, r in df.iterrows()]
            notes.append("Excluded: " + "; ".join(parts) + ".")
    return notes


# ---------------------------------------------------------------- renderers
def to_markdown(df: pd.DataFrame, notes: list[str]) -> str:
    cols = [c for c in df.columns if c != "_kind"]
    esc = lambda s: str(s).replace("|", "\\|")
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [esc(r[c]) for c in cols]
        if r["_kind"] == "macro":
            cells = [f"*{c}*" if c else c for c in cells]
        elif r["_kind"] == "block":
            cells = [f"**{cells[0]}**"] + cells[1:]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n\n" + "\n".join(f"- {n}" for n in notes) + "\n"


_TEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
        "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}", DAGGER: r"$\dagger$", "Δ": r"$\Delta$"}


def tex_escape(s) -> str:
    return "".join(_TEX.get(ch, ch) for ch in str(s))


def to_latex(df: pd.DataFrame, notes: list[str]) -> str:
    cols = [c for c in df.columns if c != "_kind"]
    n = len(cols)
    out = [r"\begin{tabular}{" + "ll" + "r" * (n - 2) + "}", r"\toprule",
           " & ".join(tex_escape(c) for c in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        if r["_kind"] == "block":
            out += [r"\midrule", r"\multicolumn{%d}{l}{\textit{%s}} \\" % (n, tex_escape(r[cols[0]]))]
            continue
        if r["_kind"] == "macro":
            out.append(r"\midrule")
        out.append(" & ".join(tex_escape(r[c]) for c in cols) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", ""]
    out += [r"{\footnotesize\raggedright " + tex_escape(nt) + r"\par}" for nt in notes]
    return "\n".join(out) + "\n"


def _write(out: Path, stem: str, df: pd.DataFrame, notes: list[str]):
    df.drop(columns="_kind").to_csv(out / f"{stem}.csv", index=False)
    (out / f"{stem}.md").write_text(to_markdown(df, notes))
    (out / f"{stem}.tex").write_text(to_latex(df, notes))


# ---------------------------------------------------------------- figures
def _style():
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.facecolor": "white",
                         "savefig.facecolor": "white"})


def _save(fig, figdir: Path, stem: str):
    figdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figdir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(figdir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _forest(paired, metric, stem, figdir, xlabel, annot):
    sub = paired[paired["metric"] == metric]
    if sub.empty:
        return None
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(9, max(3, 0.32 * sub.groupby("endpoint").size().max() + 1.6)),
                             sharex=True, squeeze=False)
    titles = {"PFI": "PFI (primary endpoint)", "OS": "OS (secondary endpoint)"}
    for ax, ep in zip(axes[0], MAIN_ENDPOINTS):
        g = sub[sub["endpoint"] == ep].copy()
        ax.set_title(titles[ep], loc="left", fontsize=10)
        if g.empty:
            ax.text(0.5, 0.5, "no eligible cohorts", ha="center", va="center", color=MUTED,
                    transform=ax.transAxes)
            ax.set_yticks([])
            continue
        g["is_crc_"] = g["cohort"].map(is_crc)
        g["is_low_"] = g["eligibility"] == LOW
        g = g.sort_values(["is_crc_", "is_low_", "cohort"]).reset_index(drop=True)
        col = ENDPOINT_COLOR[ep]
        for i, r in g.iterrows():
            y = len(g) - 1 - i
            xerr = None
            if not (pd.isna(r["ci_low"]) or pd.isna(r["ci_high"])):
                ax.hlines(y, r["ci_low"], r["ci_high"], color=col, lw=1.6, zorder=2)
            mk = "D" if r["is_crc_"] else "o"
            ax.plot(r["delta_mean"], y, marker=mk, ms=6.5, color=col,
                    mfc="white" if r["is_low_"] else col, mew=1.6, ls="none", zorder=3)
        ax.axvline(0, color=MUTED, lw=1, ls="--", zorder=1)
        ax.set_yticks(range(len(g)))
        ax.set_yticklabels([f"{r.cohort}{DAGGER if r.is_low_ else ''} (n={_int(r.n_patients)}, e={_int(r.n_events)})"
                            for r in g.iloc[::-1].itertuples()])
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6, zorder=0)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", color=MUTED, mfc=MUTED, ls="none", label="primary-eligible"),
               Line2D([], [], marker="o", color=MUTED, mfc="white", mew=1.6, ls="none",
                      label=f"{DAGGER} secondary low-power"),
               Line2D([], [], marker="D", color=MUTED, mfc=MUTED, ls="none", label="CRC (COAD+READ), secondary")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(annot, fontsize=9, color=MUTED, y=1.0)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    _save(fig, figdir, stem)
    return stem


def _scatter(paired, figdir):
    sub = paired[paired["metric"] == "uno_c"]
    if sub.empty:
        return None
    _style()
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    vals = pd.concat([sub["mean_full"], sub["mean_eaf"]]).dropna()
    lo, hi = max(0.0, vals.min() - 0.05), min(1.0, vals.max() + 0.05)
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--", zorder=1)
    for ep in sorted(sub["endpoint"].unique()):
        col = ENDPOINT_COLOR.get(ep, "#666666")
        for r in sub[sub["endpoint"] == ep].itertuples():
            low = r.eligibility == LOW
            if not (pd.isna(r.ci_low) or pd.isna(r.ci_high)):
                ax.vlines(r.mean_full, r.mean_full + r.ci_low, r.mean_full + r.ci_high,
                          color=col, lw=1.2, alpha=0.7, zorder=2)
            ax.plot(r.mean_full, r.mean_eaf, marker="D" if is_crc(r.cohort) else "o", ms=6.5,
                    color=col, mfc="white" if low else col, mew=1.5, ls="none", zorder=3)
            ax.annotate(f"{r.cohort}{DAGGER if low else ''}", (r.mean_full, r.mean_eaf),
                        textcoords="offset points", xytext=(4, 4), fontsize=6.5, color=INK)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Full Uno C")
    ax.set_ylabel("EAF Uno C")
    ax.grid(color="#e5e5e5", lw=0.6, zorder=0)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", color=ENDPOINT_COLOR.get(e, "#666666"), ls="none", label=e)
         for e in sorted(sub["endpoint"].unique())]
    h += [Line2D([], [], marker="o", color=MUTED, mfc="white", mew=1.5, ls="none", label=f"{DAGGER} low-power"),
          Line2D([], [], marker="D", color=MUTED, mfc=MUTED, ls="none", label="CRC")]
    ax.legend(handles=h, frameon=False, loc="upper left", fontsize=8)
    ax.set_title("Uno C: above the diagonal favours EAF; bars = 95% CI of Δ", loc="left", fontsize=9)
    _save(fig, figdir, "scatter_uno_c_full_vs_eaf")
    return "scatter_uno_c_full_vs_eaf"


def make_figures(paired: pd.DataFrame, figdir: Path) -> list[str]:
    made = [_forest(paired, "uno_c", "forest_delta_uno_c", figdir, "Δ Uno C (EAF - Full) [95% CI]",
                    "Right of zero favours EAF (higher Uno C is better)"),
            _scatter(paired, figdir),
            _forest(paired, "ibs", "forest_delta_ibs", figdir, "Δ IBS (EAF - Full) [95% CI]",
                    "IBS: lower is better; left of zero (negative Δ) favours EAF")]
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

    df, dag = build_table(paired, MAIN_ENDPOINTS, "main")
    _write(out, "main_table", df, footnotes(run_dir, dag, flags))
    for ep in MAIN_ENDPOINTS:
        d, dg = build_table(paired, (ep,), "main")
        _write(out, f"main_table_{ep}", d, footnotes(run_dir, dg, flags))
    s, dg = build_table(paired, MAIN_ENDPOINTS, "secondary")
    s.drop(columns="_kind").to_csv(out / "main_table_secondary.csv", index=False)
    (out / "main_table_secondary.md").write_text(to_markdown(s, footnotes(run_dir, dg, flags, False)))
    extra = [e for e in sorted(paired["endpoint"].unique()) if e not in MAIN_ENDPOINTS]
    if extra:
        d, dg = build_table(paired, extra, "main")
        _write(out, "main_table_supplementary", d, footnotes(run_dir, dg, flags))
    figs = make_figures(paired, out / "figures")
    print(f"wrote survival tables + figures {figs} for {Path(run_dir).name} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
