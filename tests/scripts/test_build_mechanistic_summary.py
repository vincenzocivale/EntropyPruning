"""End-to-end test of scripts/analysis/build_mechanistic_summary.py and analyze_tile_sensitivity.py on synthetic inputs."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.wsi_pipeline import mechanistic_summary as ms
from tests.helpers.no_gpu import forbid_gpu
from tests.wsi_pipeline.test_mechanistic_summary import make_synthetic_sources

ROOT = Path(__file__).resolve().parents[2] / "scripts" / "analysis"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _argv(dirs, out_base):
    return ["--geometry-dir", str(dirs["geometry"]), "--prediction-dir", str(dirs["prediction"]),
            "--task-geometry-dir", str(dirs["task_geometry"]), "--panel-run", str(dirs["panel"]),
            "--hardening-dir", str(dirs["hardening"]), "--out-base", str(out_base), "--n-boot", "20"]


def test_build_end_to_end(tmp_path, monkeypatch):
    mod = _load("build_mechanistic_summary")
    dirs = make_synthetic_sources(tmp_path / "in")
    out_base = tmp_path / "out"
    with forbid_gpu(monkeypatch):
        assert mod.main(_argv(dirs, out_base)) == 0
    (run,) = list(out_base.iterdir())
    done = json.loads((run / "RUN_COMPLETE.json").read_text())
    assert done["status"] == "complete" and done["cpu_only"] is True and done["gpu_used"] is False
    assert done["sources_unchanged"] is True and done["n_tasks"] == 6
    assert done["causal_claims_made"] is False and done["exploratory_correlations_flagged"] is True
    for f in ("mechanistic_relation_table.csv", "mechanistic_relation_table.md", "mechanistic_relation_table.tex",
              "mechanistic_summary.md", "mechanistic_summary.json", "tile_sensitivity.csv", "tile_sensitivity_bins.csv"):
        assert (run / f).is_file(), f
    payload = json.loads((run / "mechanistic_summary.json").read_text())
    assert set(payload["sources"]["ignored_dirs"]) == set(ms.IGNORED_DIRS) and len(payload["sources"]["sha256"]) == 13
    assert not (run / "RUN_ABORTED.json").exists()


def test_build_refuses_ignored_dir_and_aborts_cleanly(tmp_path):
    mod = _load("build_mechanistic_summary")
    dirs = make_synthetic_sources(tmp_path / "in")
    bad = tmp_path / ms.IGNORED_DIRS[0]
    bad.mkdir()
    for f in dirs["prediction"].iterdir():
        (bad / f.name).write_bytes(f.read_bytes())
    dirs["prediction"] = bad
    with pytest.raises(ValueError):
        mod.main(_argv(dirs, tmp_path / "out"))
    assert not (tmp_path / "out").exists()  # nothing written


def test_out_dir_fresh_and_abort_marker(tmp_path):
    mod = _load("build_mechanistic_summary")
    dirs = make_synthetic_sources(tmp_path / "in")
    (dirs["hardening"] / "hardening_task_table.csv").write_text("task,metric,bh_family\n")  # broken -> abort
    with pytest.raises(Exception):
        mod.main(_argv(dirs, tmp_path / "out"))
    (run,) = list((tmp_path / "out").iterdir())
    assert (run / "RUN_ABORTED.json").is_file() and not (run / "RUN_COMPLETE.json").exists()


def test_tile_script_standalone(tmp_path, monkeypatch):
    mod = _load("analyze_tile_sensitivity")
    dirs = make_synthetic_sources(tmp_path / "in")
    with forbid_gpu(monkeypatch):
        rc = mod.main(["--geometry-dir", str(dirs["geometry"]), "--prediction-dir", str(dirs["prediction"]),
                       "--out-base", str(tmp_path / "out"), "--n-boot", "20"])
    assert rc == 0
    (run,) = list((tmp_path / "out").iterdir())
    assert (run / "tile_sensitivity.csv").is_file() and (run / "figures" / "tile_sensitivity.pdf").is_file()
