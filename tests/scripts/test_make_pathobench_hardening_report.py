from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

from tests.helpers.no_gpu import forbid_gpu

MOD = Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "make_pathobench_hardening_report.py"
spec = importlib.util.spec_from_file_location("make_pathobench_hardening_report", MOD)
mod = importlib.util.module_from_spec(spec)
sys.modules["make_pathobench_hardening_report"] = mod
spec.loader.exec_module(mod)


def test_figures(tmp_path, monkeypatch):
    rows = [dict(task="a/x", family="morphology", type="multiclass", metric="macro_auroc_ovr", delta=0.0, ci_low=-0.02, ci_high=0.02,
                 R=float("nan"), R_ci_low=float("nan"), R_ci_high=float("nan"), R_status="R_not_defined_multiclass", heterogeneity_class="preserved"),
            dict(task="b/y", family="molecular", type="binary", metric="auroc", delta=-0.05, ci_low=-0.08, ci_high=-0.02,
                 R=0.8, R_ci_low=0.7, R_ci_high=0.9, R_status="R_reported", heterogeneity_class="modest_degradation"),
            dict(task="b/y", family="molecular", type="binary", metric="auprc", delta=-0.05, ci_low=-0.08, ci_high=-0.02,
                 R=float("nan"), R_ci_low=float("nan"), R_ci_high=float("nan"), R_status="not_applicable_auprc", heterogeneity_class=float("nan"))]
    pd.DataFrame(rows).to_csv(tmp_path / "hardening_task_table.csv", index=False)
    with forbid_gpu(monkeypatch):
        made = mod.build(tmp_path)
    assert made == ["forest_heterogeneity", "retention_vs_delta"]
    for s in made:
        assert (tmp_path / "figures" / f"{s}.pdf").stat().st_size > 0 and (tmp_path / "figures" / f"{s}.png").stat().st_size > 0
