"""Synthetic CLI tests (tmp_path, sandbox, no GPU) for scripts/evaluation/evaluate_pathobench_extension.py,
including compatibility with scripts/evaluation/make_pathobench_main_table.py (unedited)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from tests.helpers.no_gpu import forbid_gpu

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts" / "evaluation"))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


script = _load("evaluate_pathobench_extension_for_test", _ROOT / "scripts" / "evaluation" / "evaluate_pathobench_extension.py")
tx = _load("test_pathobench_extension_factory", _ROOT / "tests" / "wsi_pipeline" / "test_pathobench_extension.py")
fx = tx.fx
import make_pathobench_main_table as mp  # noqa: E402

REAL_CONFIG = tx.REAL_CONFIG


def _argv(root, cfgp, out, *extra, group="gz"):
    return ["--group", group, "--data-root", str(root), "--config", str(cfgp), "--out-root", str(out), "--n-bootstrap", "30", *extra]


def test_dry_run_with_missing_eaf_caches_reports_cache_incomplete_and_writes_nothing(tmp_path, capsys, monkeypatch):
    root, cfgp = tx.make_ext_store(tmp_path)
    import shutil
    for d in ("dv_v1", "dz_v1"):
        shutil.rmtree(root / "caches/wsi_eaf" / d / "src01_keep15")
    out = tmp_path / "out"
    with forbid_gpu(monkeypatch):
        for g, n in (("gz", 2), ("gv", 1)):
            assert script.main(_argv(root, cfgp, out, "--dry-run", group=g), survival_runner=fx._stub_survival()) == 0
            txt = capsys.readouterr().out
            assert txt.count("EXCLUDED: representation_cache_incomplete") == n and f"0 task(s) would run, {n} excluded" in txt
            assert "k_fold" in txt and "unique_test_cases=" in txt and "dropped slides:" in txt and "coverage of labelled slides" in txt
    assert not out.exists()
    # exploratory status is visible in the plan even when the cache is missing
    script.main(_argv(root, cfgp, out, "--dry-run"), survival_runner=fx._stub_survival())
    assert "status=survival_uncensored_selected_on_event" in capsys.readouterr().out


def test_dry_run_ready_counts(tmp_path, capsys):
    root, cfgp = tx.make_ext_store(tmp_path)
    assert script.main(_argv(root, cfgp, tmp_path / "o", "--dry-run"), survival_runner=fx._stub_survival()) == 0
    txt = capsys.readouterr().out
    assert "2 task(s) would run, 0 excluded" in txt and "-> READY" in txt and "eligibility=secondary_exploratory" in txt


def test_group_is_required_and_unknown_group_or_task_rejected(tmp_path):
    root, cfgp = tx.make_ext_store(tmp_path)
    with pytest.raises(SystemExit):
        script.main(["--data-root", str(root), "--config", str(cfgp), "--dry-run"])
    with pytest.raises(SystemExit, match="unknown_task_group"):
        script.main(_argv(root, cfgp, tmp_path / "o", "--dry-run", group="nope"))
    with pytest.raises(SystemExit, match="not in group"):
        script.main(_argv(root, cfgp, tmp_path / "o", "--dry-run", "--tasks", "OS_X", group="gz"))


def test_no_runnable_task_returns_2_and_writes_nothing(tmp_path):
    root, cfgp = tx.make_ext_store(tmp_path, eaf_missing=["SR_T005_01", "SR_T006_01", "SR_T007_01"])
    out = tmp_path / "out"
    assert script.main(_argv(root, cfgp, out), survival_runner=fx._stub_survival()) == 2
    assert not out.exists()


def test_group_run_only_runs_its_group_and_tasks_filter(tmp_path):
    root, cfgp = tx.make_ext_store(tmp_path)
    out = tmp_path / "out"
    assert script.main(_argv(root, cfgp, out, "--tasks", "bin", group="gz"), survival_runner=fx._stub_survival()) == 0
    (run,) = list((out / "synthetic_ext_v1" / "gz").iterdir())
    assert {r["task"] for r in fx.read_csv(run / "paired_deltas.csv")} == {"bin"}
    comp = json.loads((run / "RUN_COMPLETE.json").read_text())
    assert comp["group"] == "gz" and comp["n_tasks_run"] == 1
    assert not (out / "synthetic_ext_v1" / "gv").exists()


def test_builder_works_unedited_on_extension_run_and_dagger_marks_exploratory(tmp_path):
    root, cfgp = tx.make_ext_store(tmp_path)
    out = tmp_path / "out"
    assert script.main(_argv(root, cfgp, out), survival_runner=fx._stub_survival()) == 0
    (run,) = list((out / "synthetic_ext_v1" / "gz").iterdir())
    assert mp.main(["--run-dir", str(run), "--out-dir", str(tmp_path / "tables")]) == 0
    md = (tmp_path / "tables" / "main_table.md").read_text()
    assert f"OS{mp.DAGGER}" in md                                    # exploratory survival task shown, with the dagger
    assert "| bin |" in md and "Survival family" in md
    macro_lines = [ln for ln in md.splitlines() if "macro-average over primary tasks" in ln]
    assert any("survival" in ln and "n=0" in ln for ln in macro_lines)      # exploratory OS is in NO primary macro
    assert any("molecular" in ln and "n=1" in ln for ln in macro_lines)
    sec = (tmp_path / "tables" / "main_table.csv")
    assert sec.exists() and (tmp_path / "tables" / "figures").is_dir()
    ok, msg, flags = mp.check_run(run)
    assert ok and flags["audit_ok"] is True and flags["metrics_validated"] is True


def test_builder_drops_a_literal_secondary_exploratory_eligibility_hence_the_mapping(tmp_path):
    """Documents WHY paired_deltas.csv carries `secondary_low_power` for the exploratory task: the unedited builder only
    keeps primary / secondary_low_power rows."""
    import pandas as pd
    root, cfgp = tx.make_ext_store(tmp_path)
    out = tmp_path / "out"
    script.main(_argv(root, cfgp, out), survival_runner=fx._stub_survival())
    (run,) = list((out / "synthetic_ext_v1" / "gz").iterdir())
    p = pd.read_csv(run / "paired_deltas.csv")
    p.loc[p["task"] == "OS", "eligibility"] = "secondary_exploratory"
    p.to_csv(run / "paired_deltas.csv", index=False)
    assert "OS" not in set(mp.load_paired(run)["task"])


def test_script_does_not_touch_panel_config_and_forbids_gpu(tmp_path, monkeypatch):
    import hashlib
    panel = tx.PANEL_CONFIG
    before = hashlib.sha256(panel.read_bytes()).hexdigest()
    root, cfgp = tx.make_ext_store(tmp_path)
    with forbid_gpu(monkeypatch):
        assert script.main(_argv(root, cfgp, tmp_path / "out", "--n-bootstrap", "20", group="gv"), survival_runner=fx._stub_survival()) == 0
    assert hashlib.sha256(panel.read_bytes()).hexdigest() == before
    import os
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""


@pytest.mark.real_read_only
@pytest.mark.parametrize("group,n", [("valentino_surv", 2), ("surgen", 5), ("valentino_braf", 5)])
def test_real_dry_run_is_read_only(group, n, real_store_root, capsys, tmp_path):
    if real_store_root is None or not (real_store_root / "datasets").is_dir():
        pytest.skip("real store not available")
    assert script.main(["--group", group, "--config", str(REAL_CONFIG), "--dry-run"]) == 0
    txt = capsys.readouterr().out
    assert f"group={group}" in txt and txt.count("coverage of labelled slides") == n
    assert "Nothing written." in txt
