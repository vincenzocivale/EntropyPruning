from __future__ import annotations

import json
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.wsi_pipeline import pathobench_hardening as ph
from src.wsi_pipeline import pathobench_panel as pp
from src.wsi_pipeline import prediction_preservation as pv
from tests.helpers.no_gpu import forbid_gpu
from tests.wsi_pipeline.test_prediction_preservation import make_pred

REPS = pv.REPS


@pytest.fixture(autouse=True)
def _nogpu(monkeypatch):
    with forbid_gpu(monkeypatch):
        yield


def make_source(tmp_path: Path, n_boot=40) -> Path:
    src = tmp_path / "src_run"
    src.mkdir()
    pred = make_pred(n=100, K=2, seed=4, cases_per=1, task="t")
    pred.to_csv(src / "predictions.csv", index=False)
    td = ph.load_task_data(pred, "d", "t", REPS)
    pooled = {r: pp.point_metrics(td.y, td.proba[r], 2) for r in REPS}
    tr = [{"dataset": "d", "task": "t", "representation": r, "metric": m, "value_pooled": pooled[r][m]} for r in REPS for m in ("auroc", "balanced_accuracy")]
    boot = pp.clustered_shared_draw_bootstrap(td.y, td.proba[REPS[0]], td.proba[REPS[1]], td.cases, 2, metrics=("auroc",), n_bootstrap=n_boot,
                                              seed=42, task_id="d/t")
    lo, hi = pp.percentile_ci(boot["auroc"].delta_reps)
    pdl = [{"dataset": "d", "task": "t", "family": "molecular", "task_type": "binary_classification", "metric": "auroc",
            "delta": pooled[REPS[1]]["auroc"] - pooled[REPS[0]]["auroc"], "ci_low": lo, "ci_high": hi},
           {"dataset": "d", "task": "t", "family": "molecular", "task_type": "binary_classification", "metric": "balanced_accuracy",
            "delta": pooled[REPS[1]]["balanced_accuracy"] - pooled[REPS[0]]["balanced_accuracy"], "ci_low": 0, "ci_high": 0}]
    pd.DataFrame(tr).to_csv(src / "task_results.csv", index=False)
    pd.DataFrame(pdl).to_csv(src / "paired_deltas.csv", index=False)
    return src


def test_end_to_end_tmp_only(tmp_path, monkeypatch):
    src = make_source(tmp_path)
    before = ph.sha256_tree(src)
    out_base = tmp_path / "out"
    d = pv.run(src, out_base, tasks=["d/t"], n_bootstrap=40, seed=42, timestamp="20260101T000000Z")
    assert d.parent == out_base and d.is_relative_to(tmp_path)
    for f in ("prediction_preservation.csv", "prediction_preservation_summary.json", "per_case_shifts.csv", "run_provenance.json", "RUN_COMPLETE.json"):
        assert (d / f).exists()
    rc = json.loads((d / "RUN_COMPLETE.json").read_text())
    assert rc["cpu_only"] is True and rc["gpu_used"] is False and rc["source_run_unchanged"] is True and rc["auroc_reproduced"] is True
    assert list(pd.read_csv(d / "prediction_preservation.csv").columns) == pv.CSV_COLUMNS
    assert list(pd.read_csv(d / "per_case_shifts.csv").columns) == pv.SHIFT_COLUMNS
    assert ph.sha256_tree(src) == before          # source untouched
    with pytest.raises(FileExistsError):           # fresh dir only
        pv.run(src, out_base, tasks=["d/t"], n_bootstrap=40, timestamp="20260101T000000Z")


def test_mismatch_aborts_loudly(tmp_path):
    src = make_source(tmp_path)
    tr = pd.read_csv(src / "task_results.csv")
    tr.loc[0, "value_pooled"] += 1e-3
    tr.to_csv(src / "task_results.csv", index=False)
    with pytest.raises(pv.PreservationError):
        pv.run(src, tmp_path / "out", tasks=["d/t"], n_bootstrap=40, timestamp="20260101T000001Z")
    assert (tmp_path / "out" / "20260101T000001Z" / "RUN_ABORTED.json").exists()
    assert not (tmp_path / "out" / "20260101T000001Z" / "RUN_COMPLETE.json").exists()


def test_script_runs_cpu_only(tmp_path, monkeypatch):
    src = make_source(tmp_path)
    script = Path(pv.REPO_ROOT) / "scripts" / "analysis" / "analyze_prediction_preservation.py"
    monkeypatch.setattr(sys, "argv", [str(script)])
    ns = runpy.run_path(str(script), run_name="not_main")
    rc = ns["main"](["--source-run", str(src), "--out-base", str(tmp_path / "o2"), "--tasks", "d/t", "--n-bootstrap", "40", "--timestamp", "20260101T000002Z"])
    assert rc == 0 and (tmp_path / "o2" / "20260101T000002Z" / "RUN_COMPLETE.json").exists()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
