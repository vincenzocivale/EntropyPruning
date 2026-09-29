"""CPU-only tests for `--strict` readiness exit behavior and
`run_benchmark.py --execute` dispatch, against the real committed registry
(configs/registry/*.toml).

* `--strict` audit tests read the real $EAF_WSI_ROOT (marked ``real_read_only``;
  the audit script only reads).
* `--execute` tests run against an empty tmp sandbox store, so dispatch and
  readiness-blocker logic are exercised without touching real data or results.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers.store_guard import make_sandbox_store

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("EAF_WSI_ROOT") or "/nonexistent-eaf-wsi-root")

_needs_real = pytest.mark.skipif(not DATA_ROOT.exists(), reason="requires the real $EAF_WSI_ROOT on this machine")


def _run(args: list[str], root: Path = DATA_ROOT) -> subprocess.CompletedProcess:
    env = dict(os.environ, EAF_WSI_ROOT=str(root))
    return subprocess.run([sys.executable, *args], cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120)


@pytest.mark.real_read_only
@_needs_real
def test_strict_external_v1_eaf_final_passes() -> None:
    result = _run(["scripts/evaluation/audit_wsi_readiness.py", "--benchmark", "external_v1", "--representation", "eaf_final", "--strict"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "UNRESOLVED_MODEL" not in result.stdout


@pytest.mark.real_read_only
@_needs_real
def test_strict_pathobench_core_v1_fails_on_survival_blocked_evaluator() -> None:
    result = _run(["scripts/evaluation/audit_wsi_readiness.py", "--benchmark", "pathobench_core_v1", "--representation", "full_tile__full_wsi", "--strict"])
    assert result.returncode == 1
    assert "BLOCKED_EVALUATOR" in result.stdout


def test_run_benchmark_execute_external_v1_reports_blocker_not_crash(tmp_path) -> None:
    sandbox = make_sandbox_store(tmp_path / "store")
    result = _run(["scripts/evaluation/run_benchmark.py", "--benchmark", "external_v1", "--representation", "eaf_final", "--execute"], root=sandbox)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["representation_id"] == "src01_keep15"
    for outcome in payload["outcomes"]:
        # Section 8: dispatch is now real. A task's cache existing on disk is
        # actually executed (EXECUTED/EXECUTION_FAILED); a task with no cache
        # yet reports READY_FOR_EXECUTION rather than fabricating a result.
        assert outcome["status"] in {"BLOCKED_MULTI_ROOT", "BLOCKED_RAW", "READY_FOR_EXECUTION", "EXECUTED", "EXECUTION_FAILED", "READINESS_FAILED"}


def test_run_benchmark_execute_pathobench_survival_not_ready(tmp_path) -> None:
    sandbox = make_sandbox_store(tmp_path / "store")
    result = _run(["scripts/evaluation/run_benchmark.py", "--benchmark", "pathobench_core_v1", "--representation", "full_tile__full_wsi", "--execute"], root=sandbox)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    survival = [o for o in payload["outcomes"] if o["task_id"] == "pathobench_valentino_os"][0]
    assert survival["status"] == "NOT_READY"
    assert not list((sandbox / "results").rglob("*.json")), "sandboxed run must not fabricate results"
