from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.wsi_pipeline import pathobench_hardening as ph
from tests.helpers.no_gpu import forbid_gpu
from tests.wsi_pipeline.test_pathobench_hardening import REPS, make_frames

MOD = Path(__file__).resolve().parents[2] / "scripts" / "evaluation" / "harden_pathobench_panel.py"
spec = importlib.util.spec_from_file_location("harden_pathobench_panel", MOD)
mod = importlib.util.module_from_spec(spec)
sys.modules["harden_pathobench_panel"] = mod
spec.loader.exec_module(mod)


def _fake_run(tmp_path):
    pred, paired = make_frames(n_boot=2000)
    run = tmp_path / "pb" / "RUN_X"
    run.mkdir(parents=True)
    pred.to_csv(run / "predictions.csv", index=False)
    paired.to_csv(run / "paired_deltas.csv", index=False)
    (run / "RUN_COMPLETE.json").write_text("{}")
    return run


def test_end_to_end_synthetic(tmp_path, monkeypatch):
    run = _fake_run(tmp_path)
    cfg_path = tmp_path / "h.toml"
    cfg_path.write_text(Path(ph.DEFAULT_CONFIG).read_text().replace('tasks = ["bracs/slidelevel_coarse", "bracs/slidelevel_fine", "mut_het_rcc/BAP1_mutation",\n         "mut_het_rcc/PBRM1_mutation", "mut_het_rcc/SETD2_mutation", "ucla_lung/progression_regression"]', 'tasks = ["d/t"]'))
    before = ph.sha256_tree(run)
    with forbid_gpu(monkeypatch):
        out = mod.run(run, config=cfg_path)
    assert out == run.parent / "RUN_X__hardening_v1"
    assert ph.sha256_tree(run) == before                                   # source unchanged
    for f in ("hardening_task_table.csv", "hardening_family_table.csv", "hardening_summary.json", "hardening_summary.md", "RUN_COMPLETE.json"):
        assert (out / f).exists()
    rc = json.loads((out / "RUN_COMPLETE.json").read_text())
    assert rc["source_run_unchanged"] and rc["cpu_only"] and not rc["gpu_used"] and rc["reproduces_source_ci"]
    with pytest.raises(SystemExit):                                         # exist_ok=False
        mod.run(run, config=cfg_path)
