#!/usr/bin/env python
"""Build the TCGA main table (Full vs EAF) from a VALID `tcga_wsi_v1` run.

Descriptive only: per-family macro-average rows, no p-values, no cross-family mean.
Secondary-low-power tasks are marked with a dagger.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline.tcga_run_registry import (  # noqa: E402
    classify_run, default_root, latest_complete_run,
)

DAGGER = "†"
COLUMNS = ["Family", "Cohort", "Task", "N patients", "Pos %",
           "Full AUROC", "EAF AUROC", "Δ", "95% CI",
           "Full AUPRC", "EAF AUPRC", "Δ ", "95% CI "]
MACRO_LABEL = "macro-average (descriptive)"


def _f(x, nd=3):
    return "" if pd.isna(x) else f"{x:.{nd}f}"


def _sf(x, nd=3):
    return "" if pd.isna(x) else f"{x:+.{nd}f}"


def _ci(lo, hi):
    return "" if pd.isna(lo) or pd.isna(hi) else f"[{lo:+.3f}, {hi:+.3f}]"


def _metric_frame(paired: pd.DataFrame, metric: str) -> pd.DataFrame:
    return paired[paired["metric"] == metric].set_index("task_id")


def build_main_table(run_dir: Path, metrics=("auroc", "auprc"), tier="primary"):
    paired = pd.read_csv(run_dir / "paired_deltas.csv")
    if "metric_tier" in paired:
        paired = paired[paired["metric_tier"] == tier]
    auroc, auprc = _metric_frame(paired, metrics[0]), _metric_frame(paired, metrics[1])
    ids = list(dict.fromkeys(paired["task_id"]))
    tasks = pd.read_csv(run_dir / "task_results.csv")
    prev = tasks.drop_duplicates("task_id").set_index("task_id")["prevalence"] \
        if "prevalence" in tasks else pd.Series(dtype=float)
    rows, has_dagger = [], False
    meta = paired.drop_duplicates("task_id").set_index("task_id")
    ordered = sorted(ids, key=lambda t: (str(meta.loc[t, "family"]),
                                         str(meta.loc[t, "cohorts"]), str(t)))
    for fam in dict.fromkeys(str(meta.loc[t, "family"]) for t in ordered):
        fam_ids = [t for t in ordered if str(meta.loc[t, "family"]) == fam]
        for t in fam_ids:
            m = meta.loc[t]
            low = str(m.get("eligibility", "")) == "secondary_low_power"
            has_dagger |= low
            a = auroc.loc[t] if t in auroc.index else None
            p = auprc.loc[t] if t in auprc.index else None
            pv = prev.get(t, float("nan"))
            rows.append({
                "Family": fam, "Cohort": m["cohorts"],
                "Task": f"{t}{DAGGER if low else ''}",
                "N patients": int(m["n_patients"]),
                "Pos %": "" if pd.isna(pv) else f"{100 * pv:.1f}",
                "Full AUROC": _f(a["mean_a"]) if a is not None else "",
                "EAF AUROC": _f(a["mean_b"]) if a is not None else "",
                "Δ": _sf(a["delta_mean"]) if a is not None else "",
                "95% CI": _ci(a["ci_low"], a["ci_high"]) if a is not None else "",
                "Full AUPRC": _f(p["mean_a"]) if p is not None else "",
                "EAF AUPRC": _f(p["mean_b"]) if p is not None else "",
                "Δ ": _sf(p["delta_mean"]) if p is not None else "",
                "95% CI ": _ci(p["ci_low"], p["ci_high"]) if p is not None else "",
            })
        # per-family macro-average over eligible-primary tasks only (dagger excluded)
        prim = [t for t in fam_ids if str(meta.loc[t, "eligibility"]) != "secondary_low_power"]
        sel = prim or fam_ids
        def mean(df, col):
            v = [df.loc[t, col] for t in sel if t in df.index]
            return sum(v) / len(v) if v else float("nan")
        note = "" if prim else " (all tasks low-power)"
        rows.append({
            "Family": fam, "Cohort": "", "Task": f"{MACRO_LABEL}, n={len(sel)}{note}",
            "N patients": "", "Pos %": "",
            "Full AUROC": _f(mean(auroc, "mean_a")), "EAF AUROC": _f(mean(auroc, "mean_b")),
            "Δ": _sf(mean(auroc, "delta_mean")), "95% CI": "",
            "Full AUPRC": _f(mean(auprc, "mean_a")), "EAF AUPRC": _f(mean(auprc, "mean_b")),
            "Δ ": _sf(mean(auprc, "delta_mean")), "95% CI ": "",
        })
    return pd.DataFrame(rows, columns=COLUMNS), has_dagger


def footnotes(run_dir: Path, has_dagger: bool) -> list[str]:
    notes = []
    if has_dagger:
        notes.append(f"{DAGGER} secondary, low-power task (excluded from family macro-average "
                     "when primary tasks exist).")
    notes.append("Delta = EAF - Full; 95% CI from patient-clustered paired bootstrap. "
                 "Family macro-averages are descriptive; no p-values, no cross-family mean.")
    ex = run_dir / "exclusions.csv"
    if ex.exists():
        df = pd.read_csv(ex)
        if len(df):
            parts = []
            for _, r in df.iterrows():
                tid = r.get("task_id", r.iloc[0])
                why = r.get("reason", r.iloc[-1])
                parts.append(f"{tid} ({why})")
            notes.append("Excluded tasks: " + "; ".join(parts) + ".")
    return notes


def to_markdown(df: pd.DataFrame, notes: list[str]) -> str:
    def esc(s):
        return str(s).replace("|", "\\|")
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        cells = [esc(v) for v in r]
        if MACRO_LABEL in str(r["Task"]):
            cells = [f"*{c}*" if c else c for c in cells]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n\n" + "\n".join(f"- {n}" for n in notes) + "\n"


def to_latex(df: pd.DataFrame, notes: list[str]) -> str:
    def esc(s):
        s = str(s)
        for a, b in (("%", r"\%"), ("_", r"\_"), ("&", r"\&")):
            s = s.replace(a, b)
        return s.replace(DAGGER, r"$\dagger$").replace("Δ", r"$\Delta$")
    out = [r"\begin{tabular}{" + "l" * 3 + "r" * (len(df.columns) - 3) + "}", r"\toprule",
           " & ".join(esc(c) for c in df.columns) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        if MACRO_LABEL in str(r["Task"]):
            out.append(r"\midrule")
        out.append(" & ".join(esc(v) for v in r) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", ""]
    out += ["% " + n.replace("\n", " ") for n in notes]
    return "\n".join(out) + "\n"


def secondary_table(run_dir: Path) -> pd.DataFrame:
    paired = pd.read_csv(run_dir / "paired_deltas.csv")
    sec = paired[paired["metric_tier"] == "secondary"] if "metric_tier" in paired else paired.iloc[0:0]
    cols = ["task_id", "family", "cohorts", "eligibility", "metric", "mean_a", "mean_b",
            "delta_mean", "ci_low", "ci_high", "n_patients"]
    return sec[[c for c in cols if c in sec.columns]].reset_index(drop=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-dir", type=Path)
    g.add_argument("--latest", action="store_true")
    ap.add_argument("--representation")
    ap.add_argument("--root", type=Path, default=None, help="runs root (default from EAF_WSI_ROOT)")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: the run dir")
    args = ap.parse_args(argv)

    if args.latest:
        info = latest_complete_run(args.root or default_root(), args.representation)
        if info is None:
            print("ERROR: no complete run with audit_ok=true found", file=sys.stderr)
            return 2
    else:
        info = classify_run(args.run_dir)
        if not info.valid:
            print(f"ERROR: refusing {info.name}: status={info.status} {info.reason}",
                  file=sys.stderr)
            return 2
    run_dir = info.path
    out = args.out_dir or run_dir
    out.mkdir(parents=True, exist_ok=True)
    df, dag = build_main_table(run_dir)
    notes = footnotes(run_dir, dag)
    df.to_csv(out / "main_table.csv", index=False)
    (out / "main_table.md").write_text(to_markdown(df, notes))
    (out / "main_table.tex").write_text(to_latex(df, notes))
    secondary_table(run_dir).to_csv(out / "main_table_secondary.csv", index=False)
    print(f"wrote main table for {info.name} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
