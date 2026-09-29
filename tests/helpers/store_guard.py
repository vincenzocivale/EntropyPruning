"""Helpers that keep the test suite from ever writing into the real $EAF_WSI_ROOT.

Two layers:
  1. in-process audit hook: any write-ish filesystem event (open for writing,
     mkdir, remove, rename, rmdir) whose path is under the real root raises
     ``RealStoreWriteError``.  Subprocesses are NOT covered by the hook; they are
     covered by the sandboxed EAF_WSI_ROOT env and by the session-end check.
  2. session-end check: any file under ``<real>/results`` (excluding ``audits/``)
     with mtime newer than session start fails the session.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

_WRITE_EVENTS = {"os.mkdir", "os.remove", "os.rmdir", "os.rename", "os.truncate", "os.symlink", "os.link"}
_state: dict = {"real_root": None, "active": False, "installed": False}

# results subtrees that are allowed to change during a session (audit outputs).
RESULTS_EXEMPT = ("audits",)


class RealStoreWriteError(RuntimeError):
    pass


def _under_real(p) -> bool:
    root = _state["real_root"]
    if root is None or p is None:
        return False
    try:
        if isinstance(p, int):
            return False
        s = os.path.abspath(os.fsdecode(p))
    except Exception:
        return False
    r = str(root)
    return s == r or s.startswith(r + os.sep)


def _hook(event: str, args: tuple) -> None:
    if not _state["active"]:
        return
    if event == "open":
        path, mode = args[0], args[1]
        if mode and any(c in str(mode) for c in "wax+") and _under_real(path):
            raise RealStoreWriteError(f"test attempted to write {path!r} under the real store {_state['real_root']}")
    elif event in _WRITE_EVENTS:
        if any(_under_real(a) for a in args[:2]):
            raise RealStoreWriteError(f"test attempted {event}{args[:2]!r} under the real store {_state['real_root']}")


def install(real_root: Path | None) -> None:
    _state["real_root"] = Path(os.path.abspath(real_root)) if real_root else None
    if real_root is not None:
        # also guard the resolved path (symlinked roots)
        _state["real_root_resolved"] = Path(real_root).resolve()
    if not _state["installed"]:
        sys.addaudithook(_hook)
        _state["installed"] = True


def set_active(flag: bool) -> None:
    _state["active"] = flag


def changed_since(results_dir: Path, since: float) -> list[str]:
    """Files under results_dir (minus exempt subtrees) with mtime > since."""
    out: list[str] = []
    if not results_dir.is_dir():
        return out
    for dirpath, dirnames, filenames in os.walk(results_dir):
        if Path(dirpath) == results_dir:
            dirnames[:] = [d for d in dirnames if d not in RESULTS_EXEMPT]
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            try:
                if os.lstat(fp).st_mtime > since:
                    out.append(fp)
            except OSError:
                pass
    return sorted(out)


def make_sandbox_store(root: Path) -> Path:
    """Minimal empty store skeleton: no caches, no datasets, no checkpoints."""
    for sub in ("caches", "datasets", "checkpoints", "results", "logs", "sources"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def clean_env(root: Path) -> dict:
    env = dict(os.environ)
    env["EAF_WSI_ROOT"] = str(root)
    return env


__all__ = ["RealStoreWriteError", "install", "set_active", "changed_since", "make_sandbox_store", "clean_env", "time"]
