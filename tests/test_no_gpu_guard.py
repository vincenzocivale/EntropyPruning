import subprocess
import sys

import pytest

from src.wsi_pipeline import cpu_only
from tests.helpers.no_gpu import forbid_gpu


def test_enforce_cpu_only_hides_devices(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    cpu_only.enforce_cpu_only()
    import os
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.environ["EAF_CPU_ONLY"] == "1"


def test_forbidden_commands_detected():
    assert cpu_only.is_forbidden_command(["python", "scripts/features/export_wsi_eaf_embeddings.py", "--device", "cuda:0"])
    assert cpu_only.is_forbidden_command("python scripts/training/train_wsi_eaf.py")
    assert not cpu_only.is_forbidden_command(["python", "scripts/evaluation/audit_panda.py"])


def test_guard_blocks_extraction_launch(monkeypatch):
    with forbid_gpu(monkeypatch):
        with pytest.raises(cpu_only.GpuUseError):
            subprocess.Popen([sys.executable, "scripts/features/export_wsi_eaf_embeddings.py"])
        subprocess.run([sys.executable, "-c", "print(1)"], check=True, capture_output=True)  # harmless commands still work


def test_guard_blocks_torch_cuda_init(monkeypatch):
    torch = pytest.importorskip("torch")
    with forbid_gpu(monkeypatch):
        with pytest.raises(cpu_only.GpuUseError):
            torch.cuda.init()
