#!/usr/bin/env python
"""Build the HEST spatial-program main tables + figures (Full vs EAF) from a VALID
`hest_spatial_v1` run directory.

Descriptive only. Delta = EAF - Full; 95% CI = patient-clustered paired bootstrap
(paired_deltas.csv). Pearson/Spearman/hotspot AUROC: higher is better. RMSE, edge RMSE,
Moran |error|: lower is better (negative delta favours EAF). Programs whose Full signal is
weak (`informativeness == weak_signal`) stay in every table, italic with a double dagger,
their delta is not interpreted and they are excluded from the per-level macro row.

Tables: main_table.{csv,md,tex} (Pearson/Spearman/RMSE) and main_table_spatial.*
(edge RMSE, Moran |error|, hotspot AUROC). Figures go to figures/.

Optional qualitative maps need `qualitative_examples.csv` in the run dir with columns
slide_id, program, x, y, y_true, pred_full, pred_eaf (fixed pre-registered slides; skipped
when absent).

Exit codes: 0 ok, 2 refused (not complete / audit_ok false / patient_pairing_ok false).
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
# reuse layout/escaping/figure helpers (read-only import)
from make_survival_main_table import (  # noqa: E402
    DAGGER, INK, MUTED, _delta_ci, _f, _int, _save, _style, tex_escape as _tex_base,
)

DEFAULT_SUBPATH = Path("results/wsi_evaluation/hest_spatial/hest_spatial_v1")
WEAK = "weak_signal"
WEAK_MARK = "‡"
MACRO_LABEL = "macro-average (descriptive)"
VALIDATION_FLAGS = ("leakage_audit_ok", "metrics_validated")
BLUE = "#0072B2"  # Okabe-Ito
LOWER_BETTER = {"rmse", "edge_rmse", "moran_abs_error"}

MAIN_METRICS = [("pearson", "Pearson"), ("spearman", "Spearman"), ("rmse", "RMSE")]
SPATIAL_METRICS = [("edge_rmse", "edge RMSE"), ("moran_abs_error", "Moran |error|"),
                   ("hotspot_auroc", "hotspot AUROC")]
LEAD = ["Program", "Level", "N patients", "N spots", "Informativeness"]


def default_root() -> Path:
    return Path(os.environ["EAF_WSI_ROOT"]) / DEFAULT_SUBPATH


def tex_escape(s) -> str:
    return _tex_base(s).replace(WEAK_MARK, r"$\ddagger$")


# ---------------------------------------------------------------- run validation
def read_flags(run_dir: Path) -> dict:
    try:
        data = json.loads((Path(run_dir) / COMPLETE_NAME).read_text())
    except Exception:  # noqa: BLE001
        data = {}
    keys = ("audit_ok", "patient_pairing_ok") + VALIDATION_FLAGS
    return {k: data.get(k) for k in keys}


def check_run(run_dir: Path):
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
    if flags.get("leakage_audit_ok") is not True:
        out.append(f"LEAKAGE AUDIT NOT CONFIRMED: leakage_audit_ok={flags.get('leakage_audit_ok')!r}; "
                   "do NOT report these results as leakage-free")
    if flags.get("metrics_validated") is not True:
        out.append(f"metrics_validated={flags.get('metrics_validated')!r} (NOT confirmed true)")
    return out


# ---------------------------------------------------------------- table building
def load_paired(run_dir: Path) -> pd.DataFrame:
    p = pd.read_csv(Path(run_dir) / "paired_deltas.csv")
    p["program"] = p["program"].astype(str)
    p["level"] = p["level"].astype(str) if "level" in p else "all"
    if "informativeness" not in p:
        p["informativeness"] = "informative"
    return p


def _wide(paired: pd.DataFrame) -> dict:
    out: dict = {}
    for (prog, lvl), g in paired.groupby(["program", "level"], sort=True):
        d = {r["metric"]: r for _, r in g.iterrows()}
        d["_meta"] = g.iloc[0]
        d["_weak"] = bool((g["informativeness"] == WEAK).any())
        out[(prog, lvl)] = d
    return out


def _mv(d, metric, col):
    return d[metric][col] if metric in d else float("nan")


def _row(prog, lvl, d, metrics):
    m = d["_meta"]
    weak = d["_weak"]
    r = {"Program": f"{prog}{WEAK_MARK if weak else ''}", "Level": lvl,
         "N patients": _int(m.get("n_patients")), "N spots": _int(m.get("n_spots")),
         "Informativeness": WEAK if weak else "informative"}
    for key, lab in metrics:
        r[f"Full {lab}"] = _f(_mv(d, key, "mean_full"))
        r[f"EAF {lab}"] = _f(_mv(d, key, "mean_eaf"))
        r[f"Δ {lab} [95% CI]"] = _delta_ci(_mv(d, key, "delta_mean"), _mv(d, key, "ci_low"),
                                          _mv(d, key, "ci_high"))
    return r


def _cols(metrics):
    c = list(LEAD)
    for _, lab in metrics:
        c += [f"Full {lab}", f"EAF {lab}", f"Δ {lab} [95% CI]"]
    return c


def build_table(paired: pd.DataFrame, metrics):
    """Returns (df with `_kind` in {row, weak, macro}, has_weak)."""
    cols = _cols(metrics)
    wide = _wide(paired)
    rows, has_weak = [], False
    for lvl in sorted({k[1] for k in wide}):
        keys = sorted(k for k in wide if k[1] == lvl)
        inf = []
        for k in keys:
            r = _row(k[0], lvl, wide[k], metrics)
            weak = wide[k]["_weak"]
            has_weak |= weak
            if not weak:
                inf.append(k)
            rows.append({**r, "_kind": "weak" if weak else "row"})
        macro = {c: "" for c in cols}
        macro.update({"Program": f"{MACRO_LABEL}, n={len(inf)} informative", "Level": lvl})
        for key, lab in metrics:
            for src, dst in (("mean_full", f"Full {lab}"), ("mean_eaf", f"EAF {lab}"),
                             ("delta_mean", f"Δ {lab} [95% CI]")):
                v = [_mv(wide[k], key, src) for k in inf]
                v = [x for x in v if not pd.isna(x)]
                if v:
                    mean = sum(v) / len(v)
                    macro[dst] = f"{mean:+.3f}" if src == "delta_mean" else f"{mean:.3f}"
        rows.append({**macro, "_kind": "macro"})
    return pd.DataFrame(rows, columns=cols + ["_kind"]), has_weak


# ---------------------------------------------------------------- footnotes
def _read_csv(p: Path) -> pd.DataFrame:
    if not p.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def footnotes(run_dir: Path, has_weak: bool, flags: dict, metrics) -> list[str]:
    keys = {k for k, _ in metrics}
    notes = []
    if has_weak:
        notes.append(f"{WEAK_MARK} weak Full signal: Δ not interpreted (row italic; excluded from the "
                     "macro-average).")
    notes.append("Delta = EAF - Full; 95% CI from the patient-clustered paired bootstrap "
                 "(patients resampled with all their slides/spots, Full and EAF paired) in paired_deltas.csv.")
    hi = [lab for k, lab in metrics if k not in LOWER_BETTER]
    lo = [lab for k, lab in metrics if k in LOWER_BETTER]
    if hi:
        notes.append(", ".join(hi) + ": higher is better.")
    if lo:
        n = "; ".join(f"a negative Δ {lab} favours EAF" for lab in lo)
        notes.append(", ".join(lo) + f": lower is better; {n}.")
    notes.append("Macro-average rows are descriptive: unweighted mean over informative programs within "
                 "a level; no p-values; interpret with caution (programs are correlated, not independent tests).")
    notes.append("Run checks: " + ", ".join(f"{k}={flags.get(k)}" for k in
                 ("audit_ok", "patient_pairing_ok") + VALIDATION_FLAGS) + ".")
    if flags.get("leakage_audit_ok") is not True:
        notes.append("WARNING: leakage_audit_ok is not true; results are not confirmed leakage-free.")
    ex = _read_csv(Path(run_dir) / "exclusions_or_weak_signal.csv")
    if len(ex):
        parts = []
        for _, r in ex.iterrows():
            extra = ""
            if "full_metric_used" in ex and not pd.isna(r.get("full_metric_used")):
                extra = f"; {r.get('full_metric_used')}"
                if "threshold" in ex and not pd.isna(r.get("threshold")):
                    extra += f" < {r.get('threshold')}"
            parts.append(f"{r.get('program', '')} [{r.get('informativeness_class', '')}] "
                         f"({r.get('reason', '')}{extra})")
        notes.append("Excluded / weak signal: " + "; ".join(parts) + ".")
    return notes


# ---------------------------------------------------------------- renderers
def to_markdown(df: pd.DataFrame, notes: list[str]) -> str:
    cols = [c for c in df.columns if c != "_kind"]
    esc = lambda s: str(s).replace("|", "\\|")
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [esc(r[c]) for c in cols]
        if r["_kind"] in ("macro", "weak"):
            cells = [f"*{c}*" if c else c for c in cells]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n\n" + "\n".join(f"- {n}" for n in notes) + "\n"


def to_latex(df: pd.DataFrame, notes: list[str]) -> str:
    cols = [c for c in df.columns if c != "_kind"]
    n = len(cols)
    out = [r"\begin{tabular}{" + "lll" + "r" * (n - 3) + "}", r"\toprule",
           " & ".join(tex_escape(c) for c in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        if r["_kind"] == "macro":
            out.append(r"\midrule")
        cells = [tex_escape(r[c]) for c in cols]
        if r["_kind"] in ("macro", "weak"):
            cells = [r"\textit{%s}" % c if c else c for c in cells]
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", ""]
    out += [r"{\footnotesize\raggedright " + tex_escape(nt) + r"\par}" for nt in notes]
    return "\n".join(out) + "\n"


def _write(out: Path, stem: str, df: pd.DataFrame, notes: list[str]):
    df.drop(columns="_kind").to_csv(out / f"{stem}.csv", index=False)
    (out / f"{stem}.md").write_text(to_markdown(df, notes))
    (out / f"{stem}.tex").write_text(to_latex(df, notes))


# ---------------------------------------------------------------- figures
def _label(prog, lvl, weak, multi_level):
    s = f"{prog}{WEAK_MARK if weak else ''}"
    return f"{s} [{lvl}]" if multi_level else s


def _forest(paired, figdir):
    panels = [("pearson", "Δ Pearson (EAF - Full) [95% CI]", "higher is better; right of zero favours EAF"),
              ("rmse", "Δ RMSE (EAF - Full) [95% CI]", "lower is better; left of zero (negative Δ) favours EAF")]
    panels = [p for p in panels if (paired["metric"] == p[0]).any()]
    if not panels:
        return None
    _style()
    base = paired[paired["metric"] == panels[0][0]]
    keys = sorted({(r.level, r.program) for r in base.itertuples()})
    multi = len({k[0] for k in keys}) > 1
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), max(2.8, 0.3 * len(keys) + 1.8)),
                             squeeze=False)
    for ax, (metric, xlabel, note) in zip(axes[0], panels):
        g = paired[paired["metric"] == metric].set_index(["level", "program"])
        for i, k in enumerate(keys):
            y = len(keys) - 1 - i
            if k not in g.index:
                continue
            r = g.loc[k]
            weak = r["informativeness"] == WEAK
            col = MUTED if weak else BLUE
            if not (pd.isna(r["ci_low"]) or pd.isna(r["ci_high"])):
                ax.hlines(y, r["ci_low"], r["ci_high"], color=col, lw=1.6, zorder=2)
            ax.plot(r["delta_mean"], y, "o", ms=6.5, color=col, mfc="white" if weak else col,
                    mew=1.6, ls="none", zorder=3)
        ax.axvline(0, color=MUTED, lw=1, ls="--", zorder=1)
        ax.set_yticks(range(len(keys)))
        weakmap = {(r.level, r.program): r.informativeness == WEAK for r in base.itertuples()}
        ax.set_yticklabels([_label(k[1], k[0], weakmap.get(k, False), multi) for k in keys[::-1]])
        ax.set_xlabel(xlabel)
        ax.set_title(note, loc="left", fontsize=8, color=MUTED)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6, zorder=0)
    h = [Line2D([], [], marker="o", color=BLUE, ls="none", label="informative"),
         Line2D([], [], marker="o", color=MUTED, mfc="white", mew=1.6, ls="none",
                label=f"{WEAK_MARK} weak Full signal (Δ not interpreted)")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, figdir, "forest_delta_pearson_rmse")
    return "forest_delta_pearson_rmse"


def _scatter(paired, figdir):
    metrics = [m for m in MAIN_METRICS + SPATIAL_METRICS if (paired["metric"] == m[0]).any()]
    if not metrics:
        return None
    _style()
    n = len(metrics)
    ncol = min(3, n)
    nrow = -(-n // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.6 * nrow), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax, (key, lab) in zip(axes.ravel(), metrics):
        s = paired[paired["metric"] == key]
        vals = pd.concat([s["mean_full"], s["mean_eaf"]]).dropna()
        if vals.empty:
            continue
        pad = 0.05 * (vals.max() - vals.min() or 1.0)
        lo, hi = vals.min() - pad, vals.max() + pad
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--", zorder=1)
        for r in s.itertuples():
            weak = r.informativeness == WEAK
            col = MUTED if weak else BLUE
            ax.plot(r.mean_full, r.mean_eaf, "o", ms=6, color=col, mfc="white" if weak else col,
                    mew=1.5, ls="none", zorder=3)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel(f"Full {lab}")
        ax.set_ylabel(f"EAF {lab}")
        ax.grid(color="#e5e5e5", lw=0.6, zorder=0)
        ax.set_title("below diagonal favours EAF" if key in LOWER_BETTER else "above diagonal favours EAF",
                     loc="left", fontsize=8, color=MUTED)
    h = [Line2D([], [], marker="o", color=BLUE, ls="none", label="informative"),
         Line2D([], [], marker="o", color=MUTED, mfc="white", mew=1.5, ls="none",
                label=f"{WEAK_MARK} weak Full signal")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save(fig, figdir, "scatter_full_vs_eaf")
    return "scatter_full_vs_eaf"


QUAL_COLS = {"slide_id", "program", "x", "y", "y_true", "pred_full", "pred_eaf"}


def _qualitative(run_dir: Path, figdir: Path):
    q = _read_csv(Path(run_dir) / "qualitative_examples.csv")
    if q.empty or not QUAL_COLS <= set(q.columns):
        return []
    made = []
    for (slide, prog), g in q.groupby(["slide_id", "program"], sort=True):
        _style()
        allv = pd.concat([g["y_true"], g["pred_full"], g["pred_eaf"]]).dropna()
        vmin, vmax = allv.min(), allv.max()
        fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), squeeze=False)
        for ax, col, ttl in zip(axes[0], ("y_true", "pred_full", "pred_eaf"),
                                ("Observed", "Full", "EAF")):
            sc = ax.scatter(g["x"], g["y"], c=g[col], s=6, cmap="viridis", vmin=vmin, vmax=vmax,
                            linewidths=0)
            ax.set_title(ttl, fontsize=9)
            ax.set_aspect("equal")
            ax.invert_yaxis()
            ax.axis("off")
        fig.colorbar(sc, ax=axes[0].tolist(), fraction=0.02, pad=0.02, label=str(prog))
        fig.suptitle(f"{slide} / {prog} (pre-registered example)", fontsize=9, color=MUTED)
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in f"{slide}__{prog}")
        stem = f"spatial_map_{safe}"
        _save(fig, figdir, stem)
        made.append(stem)
    return made


def make_figures(paired: pd.DataFrame, figdir: Path, run_dir: Path | None = None) -> list[str]:
    made = [_forest(paired, figdir), _scatter(paired, figdir)]
    if run_dir is not None:
        made += _qualitative(run_dir, figdir)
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

    # Cohorts (breast/kidney) and analyses (primary test split / patient-rotation CV) are never mixed in
    # one table: the PRIMARY table is breast + primary_test_split, every other (cohort, analysis) pair goes
    # to tables/<cohort>__<analysis>/.
    if "cohort" in paired.columns and "analysis" in paired.columns:
        subsets = {(c, a): g for (c, a), g in paired.groupby(["cohort", "analysis"], sort=True)}
        primary = subsets.get(("breast", "primary_test_split"))
        if primary is None:
            print("ERROR: no breast/primary_test_split rows in paired_deltas.csv", file=sys.stderr)
            return 2
        jobs = [(out, primary)] + [(out / "tables" / f"{c}__{a}", g) for (c, a), g in subsets.items()]
    else:
        jobs = [(out, paired)]
    figs = []
    for dest, sub in jobs:
        dest.mkdir(parents=True, exist_ok=True)
        df, weak = build_table(sub, MAIN_METRICS)
        _write(dest, "main_table", df, footnotes(run_dir, weak, flags, MAIN_METRICS))
        sdf, sweak = build_table(sub, SPATIAL_METRICS)
        _write(dest, "main_table_spatial", sdf, footnotes(run_dir, sweak, flags, SPATIAL_METRICS))
        figs = make_figures(sub, dest / "figures", run_dir)
    print(f"wrote HEST tables + figures {figs} for {Path(run_dir).name} -> {out} "
          f"({len(jobs)} table sets; primary = breast/primary_test_split)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
