"""python scripts/ops/wait_gpu_free.py [interval_s=10] [min_free_mib=6000]

Read-only courtesy poll: block until the project GPU looks free (lock not held, no competing project process, >= min free VRAM),
polling every `interval` s WITHOUT creating job dirs. Exits 0 as soon as it is free; the actual start still goes through gpu_job.py."""
import os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.wsi_pipeline import gpu_lock as gl
interval = float(sys.argv[1]) if len(sys.argv) > 1 else 10
min_free = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
lp = gl.lock_path()
while True:
    free = False
    try:
        lock_free = (os.path.getsize(lp) == 0)   # the holder writes its record into the file and truncates it on release (read-only check)
        if lock_free:
            gl.assert_gpu_free_for_project(min_free_mib=min_free)
            free = True
    except gl.GpuBusyError:
        free = False
    if free:
        sys.exit(0)
    time.sleep(interval)
