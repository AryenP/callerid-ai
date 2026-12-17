"""NVML snapshot of the GPU the service runs on, recorded next to every latency number.

Returns ``{"available": False, "reason": ...}`` when nvidia-ml-py is missing or no NVIDIA driver is loaded, so
callers can embed the snapshot unconditionally.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any


def _try(fn: Callable[[], Any]) -> Any | None:
    try:
        return fn()
    except Exception:
        return None


def snapshot(index: int = 0) -> dict[str, Any]:
    try:
        import pynvml
    except ImportError:
        return {"available": False, "reason": "nvidia-ml-py not installed"}
    try:
        pynvml.nvmlInit()
    except Exception as exc:
        return {"available": False, "reason": f"NVML init failed: {exc}"}
    try:
        h = pynvml.nvmlDeviceGetHandleByIndex(index)
        name = pynvml.nvmlDeviceGetName(h)
        util = _try(lambda: pynvml.nvmlDeviceGetUtilizationRates(h))
        mem = _try(lambda: pynvml.nvmlDeviceGetMemoryInfo(h))
        power_mw = _try(lambda: pynvml.nvmlDeviceGetPowerUsage(h))
        limit_mw = _try(lambda: pynvml.nvmlDeviceGetEnforcedPowerLimit(h))
        driver = _try(pynvml.nvmlSystemGetDriverVersion)
        event_reasons = getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons",
                                getattr(pynvml, "nvmlDeviceGetCurrentClocksThrottleReasons", None))
        return {
            "available": True,
            "index": index,
            "name": name.decode() if isinstance(name, bytes) else name,
            "driver": driver.decode() if isinstance(driver, bytes) else driver,
            "sm_clock_mhz": _try(lambda: pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)),
            "mem_clock_mhz": _try(lambda: pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM)),
            "max_sm_clock_mhz": _try(lambda: pynvml.nvmlDeviceGetMaxClockInfo(h, pynvml.NVML_CLOCK_SM)),
            "app_sm_clock_mhz": _try(lambda: pynvml.nvmlDeviceGetApplicationsClock(h, pynvml.NVML_CLOCK_SM)),
            "temperature_c": _try(lambda: pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)),
            "power_w": None if power_mw is None else round(power_mw / 1000.0, 1),
            "power_limit_w": None if limit_mw is None else round(limit_mw / 1000.0, 1),
            "util_gpu_pct": None if util is None else util.gpu,
            "util_mem_pct": None if util is None else util.memory,
            "mem_used_mb": None if mem is None else round(mem.used / 2**20),
            "mem_total_mb": None if mem is None else round(mem.total / 2**20),
            "throttle_reasons_mask": None if event_reasons is None else _try(lambda: event_reasons(h)),
            "persistence_mode": _try(lambda: pynvml.nvmlDeviceGetPersistenceMode(h)),
        }
    finally:
        _try(pynvml.nvmlShutdown)


if __name__ == "__main__":
    print(json.dumps(snapshot(), indent=2))
