import importlib.util
import json
import os
from pathlib import Path

import pytest

from src.wsi_pipeline import gpu_lock as gl


def _rows(*cmds, me=100):
    out = [{"pid": me, "ppid": 1, "etime": "0:01", "cmd": "bash -c something"}]
    for i, c in enumerate(cmds):
        out.append({"pid": 200 + i, "ppid": 1, "etime": "1:00", "cmd": c})
    return out


def test_detects_competing_project_gpu_pipelines_but_not_tools():
    rows = _rows("python scripts/features/export_wsi_eaf_embeddings.py --device cuda:0",
                 "python scripts/features/cache_wsi_teacher.py --model titan",
                 "grep -E export_wsi_eaf somefile", "pytest tests/scripts/test_export_wsi_eaf_embeddings.py",
                 "python scripts/ops/gpu_job.py --name x -- python scripts/features/export_wsi_eaf_embeddings.py",
                 "tail -f logs/export_wsi_eaf.log", "python analyze_something.py")
    bad = gl.competing_project_processes(rows, self_pid=100)
    assert [r["pid"] for r in bad] == [200, 201]


def test_explicit_cpu_device_is_not_a_competitor():
    rows = _rows("python scripts/features/export_baseline_embeddings.py --method grid --readout titan --device cpu",
                 "python scripts/features/export_baseline_embeddings.py --readout titan --device cuda:0")
    assert [r["pid"] for r in gl.competing_project_processes(rows, self_pid=100)] == [201]


def test_ssh_to_remote_host_is_not_a_competitor():
    rows = _rows("ssh -o BatchMode=yes dune cd ~/EAF && python scripts/eaf.py cache tile --device cuda:0",
                 "python scripts/eaf.py cache tile --device cuda:0")
    assert [r["pid"] for r in gl.competing_project_processes(rows, self_pid=100)] == [201]


def test_own_process_tree_is_never_a_competitor():
    rows = [{"pid": 100, "ppid": 1, "etime": "0:01", "cmd": "python scripts/ops/gpu_job.py"},
            {"pid": 101, "ppid": 100, "etime": "0:01", "cmd": "python scripts/features/export_wsi_eaf_embeddings.py"}]
    assert gl.competing_project_processes(rows, self_pid=100) == []


def test_assert_free_raises_on_competitor_or_low_memory():
    with pytest.raises(gl.GpuBusyError, match="another project GPU pipeline"):
        gl.assert_gpu_free_for_project(rows=_rows("python scripts/eaf.py cache tile --encoder conch_v15"), smi={"used_mib": 1, "total_mib": 40000})
    with pytest.raises(gl.GpuBusyError, match="MiB free"):
        gl.assert_gpu_free_for_project(rows=_rows(), smi={"used_mib": 39000, "total_mib": 40000, "gpu": "A100"}, min_free_mib=8000)
    assert gl.assert_gpu_free_for_project(rows=_rows(), smi={"used_mib": 4, "total_mib": 40000})["used_mib"] == 4


def test_second_job_is_refused_while_the_lock_is_held(tmp_path, monkeypatch):
    monkeypatch.setattr(gl, "assert_gpu_free_for_project", lambda *a, **k: {"gpu": "fake", "used_mib": 0, "total_mib": 1})
    with gl.exclusive_gpu_job("first", command=["x"], root=tmp_path):
        assert os.environ.get("EAF_GPU_LOCK_HELD") == "1"
        with pytest.raises(gl.GpuBusyError, match="held by another job"):
            with gl.exclusive_gpu_job("second", root=tmp_path):
                pass
        assert json.loads((tmp_path / "locks" / "eaf_gpu.lock").read_text().splitlines()[-1])["job"] == "first"
    assert os.environ.get("EAF_GPU_LOCK_HELD") is None
    with gl.exclusive_gpu_job("third", root=tmp_path):  # released after the first job
        pass


def test_guard_for_cuda_respects_wrapper_flag(monkeypatch):
    monkeypatch.setenv("EAF_GPU_LOCK_HELD", "1")
    assert gl.guard_current_process_for_cuda() == {"held_by_wrapper": True}
    monkeypatch.delenv("EAF_GPU_LOCK_HELD")
    monkeypatch.setattr(gl, "assert_gpu_free_for_project", lambda *a, **k: (_ for _ in ()).throw(gl.GpuBusyError("busy")))
    with pytest.raises(gl.GpuBusyError):
        gl.guard_current_process_for_cuda()


def test_wrapper_dry_run_and_refusal(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gpu_job", Path(__file__).resolve().parents[2] / "scripts/ops/gpu_job.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setenv("EAF_WSI_ROOT", str(tmp_path))
    monkeypatch.setattr(mod.gl, "assert_gpu_free_for_project", lambda *a, **k: {"gpu": "fake", "used_mib": 4, "total_mib": 40960})
    assert mod.main(["--name", "t", "--out-dir", str(tmp_path / "j1"), "--dry-run", "--", "echo", "hi"]) == 0
    rec = json.loads((tmp_path / "j1" / "job_record.json").read_text())
    assert rec["status"] == "dry_run_ok" and rec["gpu"] == "fake" and rec["command"] == ["echo", "hi"]
    monkeypatch.setattr(mod.gl, "assert_gpu_free_for_project", lambda *a, **k: (_ for _ in ()).throw(mod.gl.GpuBusyError("busy")))
    assert mod.main(["--name", "t2", "--out-dir", str(tmp_path / "j2"), "--", "echo", "hi"]) == 3
    assert json.loads((tmp_path / "j2" / "job_record.json").read_text())["status"] == "refused_gpu_busy"


def test_wrapper_runs_a_real_cpu_command_and_records_it(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("gpu_job2", Path(__file__).resolve().parents[2] / "scripts/ops/gpu_job.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setenv("EAF_WSI_ROOT", str(tmp_path))
    monkeypatch.setattr(mod.gl, "assert_gpu_free_for_project", lambda *a, **k: {"gpu": "fake", "used_mib": 4, "total_mib": 40960})
    monkeypatch.setattr(mod.gl, "nvidia_smi_state", lambda: {"used_mib": 10, "apps": []})
    assert mod.main(["--name", "ok", "--out-dir", str(tmp_path / "o"), "--", "python", "-c", "print('done')"]) == 0
    rec = json.loads((tmp_path / "o" / "job_record.json").read_text())
    assert rec["status"] == "complete" and rec["exit_code"] == 0 and "git_commit" in rec
    assert "done" in (tmp_path / "o" / "command.log").read_text()
    assert mod.main(["--name", "bad", "--out-dir", str(tmp_path / "b"), "--", "python", "-c", "import sys; sys.exit(7)"]) == 7
    assert (tmp_path / "b" / "RUN_ABORTED.json").exists()


def test_daemonised_job_reparented_to_init_is_still_detected():
    """Regression: everything re-parented to init (pid 1) used to be excluded because init is an ancestor of the caller."""
    rows = [{"pid": 100, "ppid": 50, "etime": "0:01", "cmd": "python scripts/ops/gpu_job.py"},
            {"pid": 50, "ppid": 1, "etime": "1:00", "cmd": "bash"},
            {"pid": 300, "ppid": 1, "etime": "9:00", "cmd": "python -u scripts/features/export_wsi_eaf_embeddings.py --device cuda:0"}]
    assert [r["pid"] for r in gl.competing_project_processes(rows, self_pid=100)] == [300]


def test_refused_job_does_not_wipe_the_holders_record(tmp_path, monkeypatch):
    monkeypatch.setattr(gl, "assert_gpu_free_for_project", lambda *a, **k: {})
    with gl.exclusive_gpu_job("holder", root=tmp_path):
        for _ in range(2):
            with pytest.raises(gl.GpuBusyError):
                with gl.exclusive_gpu_job("intruder", root=tmp_path):
                    pass
        assert json.loads((tmp_path / "locks" / "eaf_gpu.lock").read_text().splitlines()[-1])["job"] == "holder"
        assert os.environ.get("EAF_GPU_LOCK_HELD") == "1"   # the holder's flag survives the refusal


def test_file_copies_are_not_competitors():
    """rsync/scp of pipeline data (the '-e ssh' contains 'sh ' and the paths contain markers) never use this GPU."""
    rows = _rows("rsync -a --partial -e ssh -o BatchMode=yes /data2/home/vcivale/data/WSI/datasets dune:/data/WSI/",
                 "/usr/bin/scp -r /data2/home/vcivale/data/WSI/caches/tile_eaf dune:/x",
                 "python scripts/eaf.py cache tile --device cuda:0")
    assert [r["pid"] for r in gl.competing_project_processes(rows, self_pid=100)] == [202]
