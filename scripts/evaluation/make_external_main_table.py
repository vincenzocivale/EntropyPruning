#!/usr/bin/env python
"""Build the TCGA->CPTAC external main table (Full vs EAF) from a VALID run.

Valid = RUN_COMPLETE.json (status complete, audit_ok true) AND an
external_split_audit.csv without any failed check (re-verified here).
Primary classifier: mlp (main_table.*); logreg sensitivity: main_table_logreg.*.
Macro rows are descriptive only; no p-values.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline.tcga_run_registry import classify_run, list_runs  # noqa: E402

DEFAULT_SUBPATH = Path("results/wsi_evaluation/tcga_cptac_external/external_v1_paper")
PRIMARY_CLASSIFIER = "mlp"
SENSITIVITY_CLASSIFIER = "logreg"
COLUMNS = ["Task", "TCGA train N", "CPTAC test N", "CPTAC prevalence",
           "Full AUROC", "EAF AUROC", "ΔAUROC [95% CI]",
           "Full AUPRC", "EAF AUPRC", "ΔAUPRC [95% CI]"]
MACRO_MARK = "macro"
MACRO_NOTE = (
    "Macro rows are descriptive (no p-values). 'per-task-equal' gives every task the same "
    "weight; 'per-biological-group' first averages tasks within a biological group and then "
    "averages groups equally, so tasks from the same cohort/biological group are not silently "
    "upweighted. Neither is an inferential summary.")


def default_root() -> Path:
    return Path(os.environ["EAF_WSI_ROOT"]) / DEFAULT_SUBPATH


def latest_valid_run(root: Path):
    ok = []
    for r in list_runs(root):
        if r.valid and audit_failures(r.path) == 0:
            ok.append(r)
    return ok[-1] if ok else None


def audit_failures(run_dir: Path) -> int:
    """Number of failed audit checks; missing file counts as failure."""
    p = Path(run_dir) / "external_split_audit.csv"
    if not p.exists():
        return 1
    df = pd.read_csv(p)
    if "passed" not in df:
        return 1
    passed = df["passed"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
    return int((~passed).sum())


def _f(x, nd=3):
    return "" if pd.isna(x) else f"{x:.{nd}f}"


def _sf(x, nd=3):
    return "" if pd.isna(x) else f"{x:+.{nd}f}"


def _ci(d, lo, hi):
    if pd.isna(d):
        return ""
    if pd.isna(lo) or pd.isna(hi):
        return _sf(d)
    return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def _cls(df: pd.DataFrame, classifier: str) -> pd.DataFrame:
    if "classifier" not in df:
        return df
    return df[df["classifier"].astype(str).str.lower() == classifier]


def _metric_row(paired, task, metric):
    s = paired[(paired["task_id"] == task) & (paired["metric"] == metric)]
    return s.iloc[0] if len(s) else None


def _macro_rows(run_dir: Path, classifier: str, paired: pd.DataFrame) -> list[dict]:
    """Macro rows from macro_summary.csv (documented schemes); fall back to per-task-equal."""
    rows = []
    ms_path = run_dir / "macro_summary.csv"
    ms = _cls(pd.read_csv(ms_path), classifier) if ms_path.exists() else None
    if ms is not None and len(ms) and {"metric", "mean_a", "mean_b", "delta_mean"} <= set(ms.columns):
        label_cols = [c for c in ("macro_type", "weighting", "scheme", "level", "scope",
                                  "biological_group") if c in ms.columns]
        ms = ms.copy()
        ms["_label"] = ms[label_cols].astype(str).agg(", ".join, axis=1) if label_cols else "macro"
        for label, g in ms.groupby("_label", sort=False):
            r = {c: "" for c in COLUMNS}
            r["Task"] = f"{label} {MACRO_MARK} (descriptive)"
            for metric, name in (("auroc", "AUROC"), ("auprc", "AUPRC")):
                m = g[g["metric"] == metric]
                if len(m):
                    m = m.iloc[0]
                    r[f"Full {name}"], r[f"EAF {name}"] = _f(m["mean_a"]), _f(m["mean_b"])
                    lo = m.get("ci_low", float("nan"))
                    hi = m.get("ci_high", float("nan"))
                    r[f"Δ{name} [95% CI]"] = _ci(m["delta_mean"], lo, hi) if not (
                        pd.isna(lo) or pd.isna(hi)) else _sf(m["delta_mean"])
            rows.append(r)
        return rows
    r = {c: "" for c in COLUMNS}
    r["Task"] = f"per-task-equal {MACRO_MARK} (descriptive)"
    for metric, name in (("auroc", "AUROC"), ("auprc", "AUPRC")):
        m = paired[paired["metric"] == metric]
        if len(m):
            r[f"Full {name}"], r[f"EAF {name}"] = _f(m["mean_a"].mean()), _f(m["mean_b"].mean())
            r[f"Δ{name} [95% CI]"] = _sf(m["delta_mean"].mean())
    return [r]


def build_main_table(run_dir: Path, classifier: str = PRIMARY_CLASSIFIER,
                     tier: str = "primary") -> pd.DataFrame:
    paired = _cls(pd.read_csv(run_dir / "paired_deltas.csv"), classifier)
    if "metric_tier" in paired:
        paired = paired[paired["metric_tier"] == tier]
    tasks = _cls(pd.read_csv(run_dir / "task_results.csv"), classifier)
    meta = tasks.drop_duplicates("task_id").set_index("task_id")
    rows = []
    for t in sorted(dict.fromkeys(paired["task_id"]), key=str):
        a, p = _metric_row(paired, t, "auroc"), _metric_row(paired, t, "auprc")
        base = a if a is not None else p
        m = meta.loc[t] if t in meta.index else None
        ntest = base["n_test_patients"] if base is not None and "n_test_patients" in base \
            else (m["n_test_patients"] if m is not None else float("nan"))
        prev = m["test_prevalence"] if m is not None and "test_prevalence" in m else float("nan")
        ntrain = m["n_train_patients"] if m is not None and "n_train_patients" in m else float("nan")
        rows.append({
            "Task": t,
            "TCGA train N": "" if pd.isna(ntrain) else int(ntrain),
            "CPTAC test N": "" if pd.isna(ntest) else int(ntest),
            "CPTAC prevalence": "" if pd.isna(prev) else f"{100 * prev:.1f}%",
            "Full AUROC": _f(a["mean_a"]) if a is not None else "",
            "EAF AUROC": _f(a["mean_b"]) if a is not None else "",
            "ΔAUROC [95% CI]": _ci(a["delta_mean"], a["ci_low"], a["ci_high"]) if a is not None else "",
            "Full AUPRC": _f(p["mean_a"]) if p is not None else "",
            "EAF AUPRC": _f(p["mean_b"]) if p is not None else "",
            "ΔAUPRC [95% CI]": _ci(p["delta_mean"], p["ci_low"], p["ci_high"]) if p is not None else "",
        })
    rows += _macro_rows(run_dir, classifier, paired)
    return pd.DataFrame(rows, columns=COLUMNS)


def secondary_table(run_dir: Path) -> pd.DataFrame:
    paired = pd.read_csv(run_dir / "paired_deltas.csv")
    if "metric_tier" in paired:
        sec = paired[paired["metric_tier"] == "secondary"]
    else:
        sec = paired[paired["metric"].isin(["balanced_accuracy", "macro_f1"])]
    cols = ["task_id", "train_cohorts", "test_cohort", "classifier", "metric", "mean_a", "mean_b",
            "delta_mean", "ci_low", "ci_high", "n_seeds", "n_test_patients", "n_test_slides"]
    return sec[[c for c in cols if c in sec.columns]].reset_index(drop=True)


def footnotes(run_dir: Path, classifier: str) -> list[str]:
    notes = [f"Classifier: {classifier}. Delta = EAF - Full on the external CPTAC test set; "
             "95% CI from patient-clustered paired bootstrap. Trained on TCGA only.",
             MACRO_NOTE]
    ex = run_dir / "exclusions.csv"
    if ex.exists():
        df = pd.read_csv(ex)
        if len(df):
            parts = [f"{r['task_id']} ({r['reason']})" for _, r in df.iterrows()]
            notes.append("Excluded tasks: " + "; ".join(parts) + ".")
    return notes


def _is_macro(task) -> bool:
    return MACRO_MARK in str(task) and "(descriptive)" in str(task)


def to_markdown(df: pd.DataFrame, notes: list[str]) -> str:
    def esc(s):
        return str(s).replace("|", "\\|")
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        cells = [esc(v) for v in r]
        if _is_macro(r["Task"]):
            cells = [f"*{c}*" if c else c for c in cells]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n\n" + "\n".join(f"- {n}" for n in notes) + "\n"


_TEX = {"\\": r"\textbackslash{}", "%": r"\%", "_": r"\_", "&": r"\&", "#": r"\#",
        "$": r"\$", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex_escape(s) -> str:
    out = "".join(_TEX.get(ch, ch) for ch in str(s))
    return out.replace("Δ", r"$\Delta$")


def to_latex(df: pd.DataFrame, notes: list[str]) -> str:
    out = [r"\begin{tabular}{l" + "r" * (len(df.columns) - 1) + "}", r"\toprule",
           " & ".join(tex_escape(c) for c in df.columns) + r" \\", r"\midrule"]
    macro_started = False
    for _, r in df.iterrows():
        if _is_macro(r["Task"]) and not macro_started:
            out.append(r"\midrule")
            macro_started = True
        out.append(" & ".join(tex_escape(v) for v in r) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", ""]
    out += ["% " + tex_escape(n).replace("\n", " ") for n in notes]
    return "\n".join(out) + "\n"


def _write(df, notes, out: Path, stem: str):
    df.to_csv(out / f"{stem}.csv", index=False)
    (out / f"{stem}.md").write_text(to_markdown(df, notes))
    (out / f"{stem}.tex").write_text(to_latex(df, notes))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-dir", type=Path)
    g.add_argument("--latest", action="store_true")
    ap.add_argument("--root", type=Path, default=None, help="runs root (default from EAF_WSI_ROOT)")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: the run dir")
    args = ap.parse_args(argv)

    if args.latest:
        info = latest_valid_run(args.root or default_root())
        if info is None:
            print("ERROR: no complete run with audit_ok=true and a clean split audit found",
                  file=sys.stderr)
            return 2
    else:
        info = classify_run(args.run_dir)
        if not info.valid:
            print(f"ERROR: refusing {info.name}: status={info.status} {info.reason}",
                  file=sys.stderr)
            return 2
        n_bad = audit_failures(info.path)
        if n_bad:
            print(f"ERROR: refusing {info.name}: external_split_audit.csv missing or has "
                  f"{n_bad} failed check(s)", file=sys.stderr)
            return 2
    run_dir = info.path
    out = args.out_dir or run_dir
    out.mkdir(parents=True, exist_ok=True)

    primary = build_main_table(run_dir, PRIMARY_CLASSIFIER)
    if not primary["Task"].map(lambda t: not _is_macro(t)).any():
        print(f"ERROR: no '{PRIMARY_CLASSIFIER}' rows in {info.name}", file=sys.stderr)
        return 2
    _write(primary, footnotes(run_dir, PRIMARY_CLASSIFIER), out, "main_table")
    sens = build_main_table(run_dir, SENSITIVITY_CLASSIFIER)
    if sens["Task"].map(lambda t: not _is_macro(t)).any():
        _write(sens, footnotes(run_dir, SENSITIVITY_CLASSIFIER) +
               ["Sensitivity analysis; primary classifier is " + PRIMARY_CLASSIFIER + "."],
               out, "main_table_logreg")
    secondary_table(run_dir).to_csv(out / "main_table_secondary.csv", index=False)
    print(f"wrote external main table for {info.name} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
