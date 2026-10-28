"""GPU energy measurement over a code block via NVML (Fig. 6: energy per 1000 slides).

Usage::

    with EnergyMeter(device_index=0) as em:
        run()                      # synchronize CUDA (torch.cuda.synchronize) before leaving the block
    em.result.joules, em.result.mean_watts, em.result.duration_s

Two sources, best first:

* ``counter``: ``nvmlDeviceGetTotalEnergyConsumption`` (mJ since driver load; Volta+), read at enter/exit.
* ``sampled``: ``nvmlDeviceGetPowerUsage`` (mW) polled by a background thread every ``interval_s``,
  integrated with the trapezoid rule over [enter, exit].

The power sampler always runs while NVML is available, so ``mean_watts`` / ``peak_watts`` come from samples
even when the counter supplies ``joules``. Without NVML (no GPU, no ``pynvml`` = ``nvidia-ml-py``, init error)
the meter degrades to ``method="unavailable"``: ``joules``/``mean_watts`` are None and ``duration_s`` is still set.
It never raises because of NVML.

Caveats (report them with the numbers):

* NVML reports BOARD energy: other processes on the same GPU are included. Measure on an idle GPU
  (``efficiency.assert_gpu_is_free``) or subtract ``idle_watts * duration_s`` from a separate idle measurement.
* NVML indices follow PCI order, not ``CUDA_VISIBLE_DEVICES`` order; pass the NVML index of the timed device.
* ``nvmlDeviceGetPowerUsage`` is a ~1 s moving average on many boards: blocks shorter than a few seconds are
  unreliable with the ``sampled`` source; repeat the block or prefer the counter.
"""
from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field


@dataclass
class EnergyReading:
    method: str  # "counter" | "sampled" | "unavailable"
    duration_s: float
    joules: float | None = None
    mean_watts: float | None = None
    peak_watts: float | None = None
    n_samples: int = 0
    device_index: int | None = None
    error: str | None = None
    samples: list = field(default_factory=list, repr=False)  # [(t_s, watts)], kept only if keep_samples

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("samples")
        return d


def _load_nvml():
    import pynvml  # provided by nvidia-ml-py

    return pynvml


def trapezoid_joules(samples: list[tuple[float, float]]) -> float | None:
    """Integral of [(t_s, watts)] (sorted by t) in joules; None for fewer than 2 samples."""
    if len(samples) < 2:
        return None
    return float(sum((t1 - t0) * (w0 + w1) / 2.0 for (t0, w0), (t1, w1) in zip(samples, samples[1:])))


class EnergyMeter:
    """Context manager measuring GPU energy of the enclosed block; result in ``self.result``."""

    def __init__(self, device_index: int = 0, *, interval_s: float = 0.02, use_counter: bool = True,
                 keep_samples: bool = False, nvml=None):
        if interval_s <= 0:
            raise ValueError("interval_s must be > 0")
        self.device_index, self.interval_s, self.use_counter = int(device_index), float(interval_s), use_counter
        self.keep_samples, self._nvml_override = keep_samples, nvml
        self.result: EnergyReading | None = None
        self._nvml = self._handle = self._thread = None
        self._stop = threading.Event()
        self._samples: list[tuple[float, float]] = []
        self._e0_mj = None
        self._error: str | None = None

    def _power_w(self) -> float:
        return self._nvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0

    def _sample_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._samples.append((time.perf_counter(), self._power_w()))
            except Exception as exc:  # noqa: BLE001 - a sampling failure must not kill the timed run
                self._error = f"power sampling: {type(exc).__name__}: {exc}"
                return
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "EnergyMeter":
        try:
            nv = self._nvml_override if self._nvml_override is not None else _load_nvml()
            nv.nvmlInit()
            self._nvml, self._handle = nv, nv.nvmlDeviceGetHandleByIndex(self.device_index)
        except Exception as exc:  # noqa: BLE001 - no GPU / no pynvml / driver error -> unavailable
            self._nvml, self._error = None, f"NVML unavailable: {type(exc).__name__}: {exc}"
        if self._nvml is not None and self.use_counter:
            try:
                self._e0_mj = float(self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))
            except Exception:  # noqa: BLE001 - NVML_ERROR_NOT_SUPPORTED on pre-Volta boards
                self._e0_mj = None
        self._t0 = time.perf_counter()
        if self._nvml is not None:
            self._thread = threading.Thread(target=self._sample_loop, name="nvml-power", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc_info) -> bool:
        t1 = time.perf_counter()
        joules = e1_mj = None
        if self._nvml is not None and self._e0_mj is not None:
            try:
                e1_mj = float(self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))
            except Exception:  # noqa: BLE001
                e1_mj = None
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=5 * self.interval_s + 1.0)
            try:  # one closing sample so the trapezoid covers [t0, t1]
                self._samples.append((time.perf_counter(), self._power_w()))
            except Exception:  # noqa: BLE001
                pass
        duration = t1 - self._t0
        watts = [w for _, w in self._samples]
        if self._nvml is None:
            method = "unavailable"
        elif e1_mj is not None and e1_mj >= self._e0_mj:
            method, joules = "counter", (e1_mj - self._e0_mj) / 1000.0
        else:
            method, joules = ("sampled", trapezoid_joules(self._samples)) if len(self._samples) >= 2 else ("unavailable", None)
        mean_w = (joules / duration if joules is not None and duration > 0
                  else (sum(watts) / len(watts) if watts else None))
        self.result = EnergyReading(method=method, duration_s=duration, joules=joules, mean_watts=mean_w,
                                    peak_watts=max(watts) if watts else None, n_samples=len(watts),
                                    device_index=self.device_index if self._nvml is not None else None,
                                    error=self._error, samples=list(self._samples) if self.keep_samples else [])
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:  # noqa: BLE001
                pass
        return False  # never swallow exceptions of the measured block


def measure_energy(fn, *args, device_index: int = 0, **kwargs):
    """``(fn(*args, **kwargs), EnergyReading)``; ``fn`` must synchronize CUDA itself before returning."""
    with EnergyMeter(device_index) as em:
        out = fn(*args, **kwargs)
    return out, em.result
