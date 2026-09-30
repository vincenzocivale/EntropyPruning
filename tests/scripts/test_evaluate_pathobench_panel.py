"""Synthetic tests (tmp_path, no real store writes) for scripts/evaluation/evaluate_pathobench_panel.py."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


script = _load("evaluate_pathobench_panel_for_test", _ROOT / "scripts" / "evaluation" / "evaluate_pathobench_panel.py")
fx = _load("test_pathobench_panel_factory", _ROOT / "tests" / "wsi_pipeline" / "test_pathobench_panel.py")


def _argv(root, cfgp, out, *extra):
    return ["--data-root", str(root), "--config", str(cfgp), "--out-root", str(out), "--n-bootstrap", "30", *extra]


def test_dry_run_prints_plan_writes_nothing_and_tolerates_missing_eaf_cache(tmp_path, capsys):
    root, cfgp = fx.make_store(tmp_path, eaf_missing_frac=1.0)
    out = tmp_path / "out"
    assert script.main(_argv(root, cfgp, out, "--dry-run"), survival_runner=fx._stub_survival()) == 0
    txt = capsys.readouterr().out
    assert not out.exists()
    assert "d1/t_bin" in txt and "k_fold" in txt and "monte_carlo" in txt and "50 independent Monte-Carlo resamples" in txt
    assert "coverage of labelled slides: full=100/100 (1.000) eaf_keep15=0/100 (0.000)" in txt
    assert "eligibility=primary" in txt and "eligibility=secondary_low_power" in txt      # t_multi has 10 cases in its minority class
    assert "EXCLUDED: representation_cache_incomplete" in txt and "0 task(s) would run, 4 excluded" in txt
    assert "no grading task" in txt


def test_dry_run_counts_ready_tasks(tmp_path, capsys):
    root, cfgp = fx.make_store(tmp_path)
    assert script.main(_argv(root, cfgp, tmp_path / "out", "--dry-run"), survival_runner=fx._stub_survival()) == 0
    txt = capsys.readouterr().out
    assert "4 task(s) would run, 0 excluded" in txt and "-> READY" in txt


def test_end_to_end_run_in_scratch_out_root(tmp_path, capsys):
    root, cfgp = fx.make_store(tmp_path)
    out = tmp_path / "out"
    assert script.main(_argv(root, cfgp, out), survival_runner=fx._stub_survival()) == 0
    (run,) = list((out / "synthetic_panel_v1").iterdir())
    assert run.name.endswith("__full_vs_eaf_keep15")
    comp = json.loads((run / "RUN_COMPLETE.json").read_text())
    assert comp["status"] == "complete" and comp["n_tasks_run"] == 4 and comp["n_bootstrap"] == 30
    prov = json.loads((run / "run_provenance.json").read_text())
    assert prov["command"] is not None and "git_sha" in prov
    assert Path(prov["cache_roots"]["eaf_keep15"]["d1"]).name == "src01_keep15"


def test_task_and_family_filters_and_unknown_names(tmp_path):
    root, cfgp = fx.make_store(tmp_path)
    out = tmp_path / "out"
    assert script.main(_argv(root, cfgp, out, "--tasks", "d1/t_bin", "t_mc")) == 0
    run = next((out / "synthetic_panel_v1").iterdir())
    assert {r["task"] for r in fx.read_csv(run / "paired_deltas.csv")} == {"t_bin", "t_mc"}
    with pytest.raises(SystemExit):
        script.main(_argv(root, cfgp, tmp_path / "o2", "--tasks", "nope"))
    with pytest.raises(SystemExit):
        script.main(_argv(root, cfgp, tmp_path / "o3", "--families", "grading"))
    assert script.main(_argv(root, cfgp, tmp_path / "o4", "--families", "morphology")) == 0


def test_no_runnable_task_returns_2_and_writes_nothing(tmp_path, capsys):
    root, cfgp = fx.make_store(tmp_path, eaf_missing_frac=0.5)
    out = tmp_path / "out"
    assert script.main(_argv(root, cfgp, out), survival_runner=fx._stub_survival()) == 2
    assert not out.exists() and "no runnable task" in capsys.readouterr().err


def test_single_class_task_never_runs(tmp_path):
    root, cfgp = fx.make_store(tmp_path, single_class=True, tasks=[fx.DEFAULT_TASKS[0], fx.DEFAULT_TASKS[1]])
    out = tmp_path / "out"
    assert script.main(_argv(root, cfgp, out)) == 0
    run = next((out / "synthetic_panel_v1").iterdir())
    assert {r["task"] for r in fx.read_csv(run / "task_results.csv")} == {"t_mc"}
    assert [(r["task"], r["reason"]) for r in fx.read_csv(run / "exclusions.csv")] == [("t_bin", "single_class")]


def test_cache_override_eaf_points_to_relocated_cache(tmp_path):
    root, cfgp = fx.make_store(tmp_path, tasks=[fx.DEFAULT_TASKS[0]])
    src = root / "caches/wsi_eaf/d1_v1/src01_keep15"
    moved = tmp_path / "elsewhere" / "eaf"
    moved.parent.mkdir()
    shutil.move(str(src), str(moved))
    out = tmp_path / "out"
    assert script.main(_argv(root, cfgp, out, "--cache-override-eaf", f"d1={moved}")) == 0
    run = next((out / "synthetic_panel_v1").iterdir())
    assert json.loads((run / "run_provenance.json").read_text())["cache_roots"]["eaf_keep15"]["d1"] == str(moved)
    assert script.main(_argv(root, cfgp, tmp_path / "o2")) == 2                                 # without override: cache missing
    with pytest.raises(SystemExit):
        script.main(_argv(root, cfgp, tmp_path / "o3", "--cache-override-eaf", "no_equals_sign"))


def test_abort_marker_and_reraise_through_cli(tmp_path):
    root, cfgp = fx.make_store(tmp_path, tasks=[fx.DEFAULT_TASKS[0]])
    out = tmp_path / "out"

    def boom(cache_dir, sid):
        raise RuntimeError("cache exploded")
    with pytest.raises(RuntimeError, match="cache exploded"):
        script.main(_argv(root, cfgp, out), load_embedding=boom)
    run = next((out / "synthetic_panel_v1").iterdir())
    assert (run / "RUN_ABORTED.json").exists() and not (run / "RUN_COMPLETE.json").exists()


@pytest.mark.real_read_only
def test_real_store_dry_run_is_read_only_and_lists_frozen_panel(tmp_path, capsys):
    real = os.environ.get("EAF_WSI_ROOT", "")
    if not real or not (Path(real) / "datasets/downstream/wsi_level/pathobench_v1/splits").is_dir():
        pytest.skip("real store not available")
    assert script.main(["--dry-run", "--out-root", str(tmp_path / "never")]) == 0
    txt = capsys.readouterr().out
    for t in ("bracs/slidelevel_coarse", "bracs/slidelevel_fine", "mut_het_rcc/BAP1_mutation", "surgen_sr386/OS", "ucla_lung/progression_regression",
              "valentino/valentino_msi"):
        assert t in txt
    assert not (tmp_path / "never").exists()
