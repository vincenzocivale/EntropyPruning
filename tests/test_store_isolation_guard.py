"""Proves the suite-wide store guard works (see tests/conftest.py)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers import store_guard

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_env_points_at_sandbox_not_real(sandbox_store_root, real_store_root):
    assert Path(os.environ["EAF_WSI_ROOT"]) == sandbox_store_root
    assert real_store_root is None or Path(os.environ["EAF_WSI_ROOT"]) != real_store_root


def test_sandbox_write_is_allowed_and_does_not_touch_real(sandbox_store_root, real_store_root):
    target = Path(os.environ["EAF_WSI_ROOT"]) / "results" / "probe" / "x.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("{}")
    assert target.exists()
    if real_store_root is not None:
        assert not (real_store_root / "results" / "probe").exists()


def test_subprocess_inherits_sandbox_root(sandbox_store_root):
    out = subprocess.run([sys.executable, "-c", "import os;print(os.environ['EAF_WSI_ROOT'])"],
                         capture_output=True, text=True, cwd=REPO_ROOT)
    assert out.stdout.strip() == str(sandbox_store_root)


def test_write_under_real_root_raises(real_store_root):
    if real_store_root is None:
        pytest.skip("no real root configured")
    victim = real_store_root / "results" / "_guard_probe_should_never_exist" / "f.txt"
    with pytest.raises(store_guard.RealStoreWriteError):
        open(victim, "w")
    with pytest.raises(store_guard.RealStoreWriteError):
        os.makedirs(victim.parent)
    assert not victim.parent.exists()
    # reads stay allowed
    assert os.path.exists(real_store_root)


def test_changed_since_detects_and_exempts_audits(tmp_path):
    import time
    (tmp_path / "audits").mkdir()
    (tmp_path / "audits" / "a.md").write_text("x")
    (tmp_path / "wsi_evaluation").mkdir()
    (tmp_path / "wsi_evaluation" / "r.json").write_text("x")
    hits = store_guard.changed_since(tmp_path, time.time() - 60)
    assert [Path(h).name for h in hits] == ["r.json"]
