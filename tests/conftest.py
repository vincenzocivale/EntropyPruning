"""Suite-wide isolation: no test may write into the real ``$EAF_WSI_ROOT``.

* Every test runs with ``EAF_WSI_ROOT`` pointed at a per-session tmp sandbox unless
  it is marked ``real_read_only`` (env left at the real store; must only read).
* An in-process audit hook makes any write under the real root raise
  ``RealStoreWriteError`` (see tests/helpers/store_guard.py).
* At session end, any file under ``<real>/results`` (except ``audits/``) modified
  since the session began fails the session (subprocess writes included).
  Caveat: a concurrent, unrelated job writing there during the session will trip it;
  set EAF_TEST_GUARD_SKIP_END_CHECK=1 to skip only that final check.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import time
from pathlib import Path

import pytest

from tests.helpers import store_guard

_REAL_ROOT_ENV = os.environ.get("EAF_WSI_ROOT") or None
REAL_ROOT = Path(_REAL_ROOT_ENV).expanduser() if _REAL_ROOT_ENV else None
_SESSION_START = time.time()
_SANDBOX = Path(tempfile.mkdtemp(prefix="eaf_test_sandbox_"))
store_guard.make_sandbox_store(_SANDBOX)
store_guard.install(REAL_ROOT)
if REAL_ROOT is not None and REAL_ROOT.resolve() != REAL_ROOT.absolute():
    store_guard._state["real_root"] = REAL_ROOT.resolve()


def pytest_configure(config):
    config.addinivalue_line("markers", "real_read_only: may read the real $EAF_WSI_ROOT, never write")


@pytest.fixture(scope="session")
def real_store_root() -> Path | None:
    return REAL_ROOT


@pytest.fixture(scope="session")
def sandbox_store_root() -> Path:
    return _SANDBOX


@pytest.fixture(autouse=True)
def _isolate_store(request, monkeypatch):
    if request.node.get_closest_marker("real_read_only") is None:
        monkeypatch.setenv("EAF_WSI_ROOT", str(_SANDBOX))
    elif REAL_ROOT is not None:
        monkeypatch.setenv("EAF_WSI_ROOT", str(REAL_ROOT))
    store_guard.set_active(True)
    try:
        yield
    finally:
        store_guard.set_active(False)


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_SANDBOX, ignore_errors=True)
    if REAL_ROOT is None or os.environ.get("EAF_TEST_GUARD_SKIP_END_CHECK") == "1":
        return
    changed = store_guard.changed_since(REAL_ROOT / "results", _SESSION_START)
    if changed:
        tr = session.config.pluginmanager.get_plugin("terminalreporter")
        msg = "REAL STORE MODIFIED DURING TEST SESSION:\n  " + "\n  ".join(changed[:50])
        if tr:
            tr.write_line(msg, red=True)
        else:
            print(msg)
        session.exitstatus = 1
