"""Runtime guard: at most ONE project GPU job at a time.

Two independent layers (both must pass before a GPU job starts):
  1. an exclusive advisory file lock (``$EAF_WSI_ROOT/locks/eaf_gpu.lock``, fcntl.flock) held for the whole job; a second
     job fails immediately (non-blocking) with :class:`GpuBusyError` and the holder's job record;
  2. a scan of the running processes of the CURRENT user for project GPU pipelines (export/teacher/TRIDENT/CONCH/TITAN/
     training scripts), excluding the caller's own process tree.
nvidia-smi is also consulted: compute apps owned by this user that match the project markers block the start; other
users' GPU usage is reported (free memory is checked against ``min_free_mib``) but never blocks, since the A100 is shared.
Pure CPU code: importing this module never touches CUDA.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

PROJECT_GPU_MARKERS = (
    "export_wsi_eaf_embeddings", "cache_wsi_teacher", "wsi_extract_fm_outputs", "scripts/eaf.py", "eaf.py cache",
    "train_tile_eaf", "train_wsi_eaf", "distill_wsi_titan", "distill_tile_encoder", "export_spatial_eaf",
    "wsi_preprocess", "trident", "run_trident", "conch", "titan",
)
# processes that mention a marker but are NOT GPU pipelines (editors, greps, this guard itself, tests)
IGNORED_PROCESS_MARKERS = ("gpu_job.py", "gpu_lock", "pytest", "grep ", "pgrep", "ps -eo", "nvidia-smi", "vim", "less ", "tail ", "git ")
# explicit CPU device flags: such a pipeline never touches the GPU (e.g. CPU baseline exports with `--readout titan`)
CPU_DEVICE_MARKERS = ("--device cpu", "--device=cpu")


class GpuBusyError(RuntimeError):
    pass


def lock_path(root=None) -> Path:
    root = root or os.environ.get("EAF_WSI_ROOT")
    if not root:
        raise RuntimeError("EAF_WSI_ROOT is required for the GPU lock")
    return Path(root) / "locks" / "eaf_gpu.lock"


def _ps_lines(user=None):
    out = subprocess.run(["ps", "-eo", "pid,ppid,user,etime,cmd", "--no-headers"], capture_output=True, text=True).stdout
    me = user or os.environ.get("USER") or ""
    rows = []
    for ln in out.splitlines():
        parts = ln.strip().split(None, 4)
        if len(parts) < 5:
            continue
        pid, ppid, usr, et, cmd = parts
        if me and usr != me:
            continue
        rows.append({"pid": int(pid), "ppid": int(ppid), "etime": et, "cmd": cmd})
    return rows


def _ancestors(rows, pid):
    """pid and its chain of parents (the shell/tmux that started us). Never includes children of those ancestors."""
    by = {r["pid"]: r for r in rows}
    out, cur = {pid}, pid
    while cur in by and by[cur]["ppid"] not in out and by[cur]["ppid"] > 0:
        cur = by[cur]["ppid"]
        out.add(cur)
    return out


def _descendants(rows, pid):
    kids, frontier = set(), {pid}
    while frontier:
        nxt = {r["pid"] for r in rows if r["ppid"] in frontier and r["pid"] not in kids and r["pid"] != pid}
        kids |= nxt
        frontier = nxt
    return kids


def competing_project_processes(rows=None, self_pid=None, markers=PROJECT_GPU_MARKERS) -> list:
    """Running processes of this user that look like project GPU pipelines.

    Excluded: this process, its ancestors (the launching shell), its own descendants, commands with an explicit
    ``--device cpu`` and ``ssh`` commands (they run on another host), ``rsync``/``scp`` (file copies, e.g.
    ``rsync -e ssh .../datasets dune:``). Everything else matching a marker
    counts, including daemonised jobs re-parented to init.
    """
    rows = _ps_lines() if rows is None else rows
    self_pid = os.getpid() if self_pid is None else self_pid
    own = _ancestors(rows, self_pid) | _descendants(rows, self_pid)
    bad = []
    for r in rows:
        if r["pid"] in own:
            continue
        low = r["cmd"].lower()
        if any(m in low for m in IGNORED_PROCESS_MARKERS) or any(m in low for m in CPU_DEVICE_MARKERS):
            continue
        if low.split(None, 1)[0].rsplit("/", 1)[-1] in ("ssh", "rsync", "scp"):  # remote host / data copy: no GPU here
            continue
        if any(m in low for m in markers) and ("python" in low or "trident" in low or "bash" in low or "sh " in low):
            bad.append(r)
    return bad


def nvidia_smi_state() -> dict:
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        name, used, total = [x.strip() for x in q[0].split(",")]
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        return {"gpu": name, "used_mib": int(used), "total_mib": int(total),
                "apps": [tuple(int(v) for v in a.split(",")) for a in apps if a.strip()]}
    except Exception as exc:  # no nvidia-smi / driver error: report, do not guess
        return {"error": repr(exc)}


def assert_gpu_free_for_project(min_free_mib: int = 8000, rows=None, smi=None) -> dict:
    """Raise GpuBusyError if a competing project GPU process exists or free VRAM is below ``min_free_mib``."""
    comp = competing_project_processes(rows)
    if comp:
        raise GpuBusyError("another project GPU pipeline is running: " + "; ".join(f"pid {r['pid']} ({r['cmd'][:80]})" for r in comp))
    smi = nvidia_smi_state() if smi is None else smi
    if "total_mib" in smi and smi["total_mib"] - smi["used_mib"] < min_free_mib:
        raise GpuBusyError(f"only {smi['total_mib'] - smi['used_mib']} MiB free on {smi.get('gpu')} (< {min_free_mib}); "
                           f"apps: {smi.get('apps')}")
    return smi


@contextmanager
def exclusive_gpu_job(name: str, command=None, root=None, min_free_mib: int = 8000, check_processes: bool = True):
    """Hold the project GPU lock for the duration of the block. Non-blocking: a second job fails at once."""
    lp = lock_path(root)
    lp.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lp, "a+")
    acquired = False
    try:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except BlockingIOError:
            fh.seek(0)
            holder = fh.read().strip().splitlines()[-1:] or ["unknown"]
            raise GpuBusyError(f"GPU lock {lp} is held by another job: {holder[0][:300]}") from None
        smi = assert_gpu_free_for_project(min_free_mib) if check_processes else nvidia_smi_state()
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps({"job": name, "pid": os.getpid(), "started": time.strftime("%FT%TZ", time.gmtime()),
                             "command": command}) + "\n")
        fh.flush()
        os.environ["EAF_GPU_LOCK_HELD"] = "1"
        yield smi
    finally:
        if acquired:  # a refused job must never touch the holder's record
            os.environ.pop("EAF_GPU_LOCK_HELD", None)
            try:
                fh.seek(0)
                fh.truncate()
                fcntl.flock(fh, fcntl.LOCK_UN)
            finally:
                fh.close()
        else:
            fh.close()


def guard_current_process_for_cuda(min_free_mib: int = 8000):
    """Defense in depth for GPU entry points (e.g. the exporter): fail unless launched under ``gpu_job.py``
    (EAF_GPU_LOCK_HELD=1) or no other project GPU pipeline/free memory problem exists. Does not take the lock itself."""
    if os.environ.get("EAF_GPU_LOCK_HELD") == "1":
        return {"held_by_wrapper": True}
    return {"held_by_wrapper": False, **assert_gpu_free_for_project(min_free_mib)}
