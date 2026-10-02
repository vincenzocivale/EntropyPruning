#!/usr/bin/env python
"""Run ONE project GPU command under the exclusive GPU lock and record a job record.

    python scripts/ops/gpu_job.py --name valentino_export --out-dir $EAF_WSI_ROOT/results/gpu_jobs/valentino -- \
        python scripts/features/export_wsi_eaf_embeddings.py --dataset-key valentino_v1 ...

Records (JSON, written exclusively into a NEW dir): GPU model, command, git commit, start/end UTC, wall time, exit code,
peak VRAM of the machine/our process tree (sampled with nvidia-smi every 5 s), free memory before start. Refuses to start
if another project GPU job holds the lock or a competing pipeline is running. CPU-only itself (never imports torch).
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.wsi_pipeline import gpu_lock as gl  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def _git(*a):
    return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()


def _sample_vram(stop, samples, pid_getter):
    while not stop.is_set():
        s = gl.nvidia_smi_state()
        if "used_mib" in s:
            mine = [m for p, m in s["apps"] if p in pid_getter()]
            samples.append((time.time(), s["used_mib"], sum(mine)))
        stop.wait(5.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", required=True, help="NEW directory for the job record and the command log")
    ap.add_argument("--min-free-mib", type=int, default=8000)
    ap.add_argument("--dry-run", action="store_true", help="check the guard and print what would run")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("command required after --")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    rec = {"name": a.name, "command": cmd, "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
           "host": os.uname().nodename, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        with gl.exclusive_gpu_job(a.name, command=cmd, min_free_mib=a.min_free_mib) as smi:
            rec.update(gpu=smi.get("gpu"), gpu_used_mib_before=smi.get("used_mib"), gpu_total_mib=smi.get("total_mib"),
                       started_utc=time.strftime("%FT%TZ", time.gmtime()))
            if a.dry_run:
                rec.update(status="dry_run_ok")
                (out / "job_record.json").write_text(json.dumps(rec, indent=2))
                print(json.dumps(rec, indent=2))
                return 0
            t0, samples, stop = time.time(), [], threading.Event()
            logf = open(out / "command.log", "x")
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=REPO, env=os.environ.copy())
            pids = lambda: {proc.pid} | {int(x) for x in subprocess.run(["pgrep", "-P", str(proc.pid)], capture_output=True, text=True).stdout.split()}
            th = threading.Thread(target=_sample_vram, args=(stop, samples, pids), daemon=True)
            th.start()
            try:
                code = proc.wait()
            finally:
                stop.set()
                th.join(timeout=10)
                logf.close()
            rec.update(status="complete" if code == 0 else "failed", exit_code=code, finished_utc=time.strftime("%FT%TZ", time.gmtime()),
                       wall_seconds=round(time.time() - t0, 1),
                       peak_vram_used_mib_total=max((s[1] for s in samples), default=None),
                       peak_vram_mib_project_process_tree=max((s[2] for s in samples), default=None), n_vram_samples=len(samples))
    except gl.GpuBusyError as exc:
        rec.update(status="refused_gpu_busy", reason=str(exc))
        (out / "job_record.json").write_text(json.dumps(rec, indent=2))
        print("REFUSED:", exc, file=sys.stderr)
        return 3
    (out / "job_record.json").write_text(json.dumps(rec, indent=2))
    if rec.get("status") == "failed":
        (out / "RUN_ABORTED.json").write_text(json.dumps({"status": "aborted", "reason": f"exit code {rec['exit_code']}", "job": a.name}, indent=2))
    print(json.dumps({k: rec[k] for k in ("name", "status", "exit_code", "wall_seconds", "peak_vram_mib_project_process_tree") if k in rec}, indent=2))
    return int(rec.get("exit_code", 0) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
