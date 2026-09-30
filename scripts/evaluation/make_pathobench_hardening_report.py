#!/usr/bin/env python
"""Figures for a PathoBench hardening dir (output of harden_pathobench_panel.py): forest_heterogeneity.{pdf,png}
and retention_vs_delta.{pdf,png} under <hardening_dir>/figures. CPU only; reads hardening_task_table.csv only."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline.cpu_only import enforce_cpu_only  # noqa: E402

enforce_cpu_only()

import argparse  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

FAMILY_ORDER = ("morphology", "molecular", "progression_outcome")
OKABE_ITO = {"morphology": "#0072B2", "molecular": "#D55E00", "progression_outcome": "#009E73"}
INK, MUTED = "#222222", "#6b6b6b"
NARROW = 0.03
NICE = {"bracs/slidelevel_coarse": "BRACS coarse", "bracs/slidelevel_fine": "BRACS fine", "mut_het_rcc/BAP1_mutation": "BAP1",
        "mut_het_rcc/PBRM1_mutation": "PBRM1", "mut_het_rcc/SETD2_mutation": "SETD2", "ucla_lung/progression_regression": "UCLA progression"}
FILLED = {"modest_degradation", "large_degradation", "positive_delta", "large_positive_delta"}   # CI excludes zero
MARKER = {"preserved": "o", "uncertain_wide_ci": "s", "modest_degradation": "v", "large_degradation": "v",
          "positive_delta": "^", "large_positive_delta": "^"}


def _style():
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
                         "axes.facecolor": "white", "savefig.facecolor": "white"})


def _save(fig, figdir: Path, stem: str):
    figdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figdir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(figdir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def primary_rows(table: pd.DataFrame) -> pd.DataFrame:
    p = table[table["metric"].isin(["auroc", "macro_auroc_ovr"]) & table["heterogeneity_class"].notna() & (table["heterogeneity_class"] != "")]
    p = p.assign(_f=p["family"].map(lambda f: FAMILY_ORDER.index(f) if f in FAMILY_ORDER else len(FAMILY_ORDER)))
    return p.sort_values(["_f", "task"], kind="stable").reset_index(drop=True)


def forest(table: pd.DataFrame, figdir: Path) -> str:
    _style()
    p = primary_rows(table)
    n = len(p)
    ypos, y, last = [], 0.0, None
    for f in p["family"]:
        if last is not None and f != last:
            y += 0.8
        ypos.append(y)
        y += 1.0
        last = f
    ypos = np.array(ypos)
    fig, ax = plt.subplots(figsize=(7.6, 0.55 * n + 1.9))
    ax.axvspan(-NARROW, NARROW, color="#eeeeee", zorder=0)
    ax.axvline(0, color=MUTED, lw=1, zorder=1)
    for yy, r in zip(ypos, p.itertuples()):
        col = OKABE_ITO.get(r.family, MUTED)
        filled = r.heterogeneity_class in FILLED
        ax.plot([r.ci_low, r.ci_high], [yy, yy], color=col, lw=1.8, solid_capstyle="butt", zorder=2)
        ax.plot(r.delta, yy, marker=MARKER[r.heterogeneity_class], ms=8, mfc=col if filled else "white", mec=col, mew=1.6, ls="none", zorder=3)
        ann = r.heterogeneity_class.replace("_", " ")
        ann += f"; R={r.R:.2f}" if r.R_status == "R_reported" else ("; R n/a (multiclass)" if r.R_status == "R_not_defined_multiclass" else "; R n/i")
        ax.annotate(ann, (1.0, yy), xycoords=("axes fraction", "data"), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(ypos)
    ax.set_yticklabels([NICE.get(t, t) + ("*" if ty == "multiclass" else "") for t, ty in zip(p["task"], p["type"])])
    ax.invert_yaxis()
    ax.set_xlabel("Δ AUROC (EAF − Full) with paired 95% CI  (*macro-AUROC OvR, multiclass)")
    lim = max(abs(p["ci_low"]).max(), abs(p["ci_high"]).max()) * 1.1
    ax.set_xlim(-lim, lim)
    ax.grid(axis="x", color="#e5e5e5", lw=0.6, zorder=0)
    fams = [f for f in FAMILY_ORDER if f in set(p["family"])]
    h = [Line2D([], [], color=OKABE_ITO[f], lw=2, label=f.replace("_", " ")) for f in fams]
    h += [Line2D([], [], marker="o", ls="none", mfc="white", mec=INK, label="CI includes 0 (open)"),
          Line2D([], [], marker="o", ls="none", mfc=INK, mec=INK, label="CI excludes 0 (filled)"),
          plt.Rectangle((0, 0), 1, 1, fc="#eeeeee", label=f"±{NARROW:.2f} guide band (illustrative)")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=7.5)
    ax.set_title("Task-specific differences, no pooled macro; R n/i = not interpretable", loc="left", fontsize=9)
    fig.tight_layout()
    _save(fig, figdir, "forest_heterogeneity")
    return "forest_heterogeneity"


def retention_vs_delta(table: pd.DataFrame, figdir: Path) -> str | None:
    p = primary_rows(table)
    p = p[p["R_status"] == "R_reported"]
    if p.empty:
        return None
    _style()
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.axhline(1, color=MUTED, lw=1, ls="--")
    ax.axvline(0, color=MUTED, lw=1)
    for r in p.itertuples():
        col = OKABE_ITO.get(r.family, MUTED)
        ax.errorbar(r.delta, r.R, yerr=[[r.R - r.R_ci_low], [r.R_ci_high - r.R]], xerr=[[r.delta - r.ci_low], [r.ci_high - r.delta]],
                    color=col, lw=1.2, marker="o", ms=7, mfc=col if r.heterogeneity_class in FILLED else "white", mew=1.4, capsize=0)
        ax.annotate(NICE.get(r.task, r.task), (r.delta, r.R), xytext=(5, 5), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel("Δ AUROC (EAF − Full)")
    ax.set_ylabel("Retention R = (AUROC_EAF − 0.5)/(AUROC_Full − 0.5)")
    ax.grid(color="#e5e5e5", lw=0.6)
    fig.tight_layout()
    _save(fig, figdir, "retention_vs_delta")
    return "retention_vs_delta"


def build(hardening_dir: Path) -> list[str]:
    d = Path(hardening_dir)
    table = pd.read_csv(d / "hardening_task_table.csv")
    figdir = d / "figures"
    return [s for s in (forest(table, figdir), retention_vs_delta(table, figdir)) if s]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hardening-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    print(f"wrote {build(a.hardening_dir)} -> {a.hardening_dir / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
