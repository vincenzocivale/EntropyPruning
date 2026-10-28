"""src/wsi_pipeline/energy.py with NVML mocked (CPU only)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.wsi_pipeline import energy  # noqa: E402


class FakeNVML:
    """Constant board power ``watts``; the energy counter advances with wall time (mJ)."""

    def __init__(self, watts=200.0, counter=True, fail_init=False):
        self.watts, self.counter, self.fail_init = watts, counter, fail_init
        self.t0 = time.perf_counter()
        self.shutdown = False

    def nvmlInit(self):
        if self.fail_init:
            raise RuntimeError("NVML Shared Library Not Found")

    def nvmlDeviceGetHandleByIndex(self, i):
        return ("h", i)

    def nvmlDeviceGetPowerUsage(self, h):
        return int(self.watts * 1000)

    def nvmlDeviceGetTotalEnergyConsumption(self, h):
        if not self.counter:
            raise RuntimeError("NVML_ERROR_NOT_SUPPORTED")
        return int(1e9 + (time.perf_counter() - self.t0) * self.watts * 1000)

    def nvmlShutdown(self):
        self.shutdown = True


def test_trapezoid():
    assert energy.trapezoid_joules([(0.0, 100.0), (1.0, 300.0), (3.0, 300.0)]) == pytest.approx(200.0 + 600.0)
    assert energy.trapezoid_joules([(0.0, 1.0)]) is None


def test_counter_source():
    nv = FakeNVML(watts=200.0)
    with energy.EnergyMeter(0, interval_s=0.01, nvml=nv) as em:
        time.sleep(0.2)
    r = em.result
    assert r.method == "counter" and nv.shutdown and r.device_index == 0
    assert r.joules == pytest.approx(200.0 * r.duration_s, rel=0.05)
    assert r.mean_watts == pytest.approx(200.0, rel=0.05) and r.peak_watts == pytest.approx(200.0)
    assert r.n_samples >= 2 and set(r.as_dict()) >= {"method", "joules", "mean_watts", "duration_s"}


def test_sampled_fallback_without_counter():
    with energy.EnergyMeter(1, interval_s=0.01, nvml=FakeNVML(watts=150.0, counter=False), keep_samples=True) as em:
        time.sleep(0.2)
    r = em.result
    assert r.method == "sampled" and r.device_index == 1 and len(r.samples) == r.n_samples >= 5
    assert r.mean_watts == pytest.approx(150.0, rel=0.05)
    assert r.joules == pytest.approx(150.0 * (r.samples[-1][0] - r.samples[0][0]), rel=1e-6)


def test_unavailable_degrades_gracefully():
    with energy.EnergyMeter(0, nvml=FakeNVML(fail_init=True)) as em:
        time.sleep(0.01)
    r = em.result
    assert r.method == "unavailable" and r.joules is None and r.mean_watts is None and r.duration_s > 0
    assert "NVML unavailable" in r.error


def test_exceptions_propagate_and_result_is_set():
    em = energy.EnergyMeter(0, interval_s=0.01, nvml=FakeNVML())
    with pytest.raises(KeyError):
        with em:
            raise KeyError("boom")
    assert em.result is not None and em.result.method == "counter"


def test_measure_energy_returns_value():
    out, r = energy.measure_energy(lambda x: x + 1, 41)
    assert out == 42 and r.method in {"counter", "sampled", "unavailable"}
