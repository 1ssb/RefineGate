"""Shared helpers for GPU establishment scripts."""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import platform
import random
import site
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def utc_stamp(suffix: str) -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{suffix}"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
    return value


def run_command(command: list[str]) -> dict[str, Any]:
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    return {
        "command": command,
        "returncode": completed.returncode,
        "elapsed_seconds": time.perf_counter() - started,
        "output": completed.stdout,
    }


def environment_snapshot() -> dict[str, Any]:
    env: dict[str, Any] = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_import_isolation": {
            "enable_user_site": bool(site.ENABLE_USER_SITE),
            "user_site": site.getusersitepackages(),
            "user_site_on_sys_path": site.getusersitepackages() in sys.path,
        },
        "environment_variables": {
            key: os.environ.get(key)
            for key in (
                "CONDA_DEFAULT_ENV",
                "CONDA_PREFIX",
                "CUDA_VISIBLE_DEVICES",
                "LD_LIBRARY_PATH",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "PYTHONNOUSERSITE",
                "PYTORCH_CUDA_ALLOC_CONF",
                "TRITON_CACHE_DIR",
                "XLA_PYTHON_CLIENT_ALLOCATOR",
                "XLA_PYTHON_CLIENT_PREALLOCATE",
            )
        },
    }
    for name in ("numpy", "scipy", "sympy", "pytest", "triton", "jax", "jaxlib", "hydra", "omegaconf"):
        try:
            module = __import__(name)
            env[name] = getattr(module, "__version__", "unknown")
        except Exception as exc:
            env[name] = {"error": repr(exc)}
    try:
        import torch

        env["torch"] = {
            "version": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device_count": int(torch.cuda.device_count()),
            "cudnn": torch.backends.cudnn.version(),
            "num_threads": int(torch.get_num_threads()),
            "num_interop_threads": int(torch.get_num_interop_threads()),
        }
        if torch.cuda.is_available():
            devices = []
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                devices.append(
                    {
                        "index": index,
                        "name": props.name,
                        "total_memory_bytes": int(props.total_memory),
                        "compute_capability": [int(props.major), int(props.minor)],
                        "multi_processor_count": int(props.multi_processor_count),
                    }
                )
            env["cuda_devices"] = devices
    except Exception as exc:
        env["torch"] = {"error": repr(exc)}
    for command_name, command in {
        "nvidia_smi": ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,pstate,clocks.current.graphics,clocks.current.memory,power.draw,power.limit", "--format=csv,noheader"],
        "nvcc": ["nvcc", "--version"],
        "nsys": ["nsys", "--version"],
        "ncu": ["ncu", "--version"],
        "gcc": ["gcc", "--version"],
        "gpp": ["g++", "--version"],
    }.items():
        result = run_command(command)
        env[command_name] = {
            "returncode": result["returncode"],
            "output": result["output"].splitlines()[:8],
        }
    return env


def cuda_sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def cuda_event_ms(function: Callable[[], Any]) -> tuple[float, int, int]:
    import torch

    cuda_sync()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    function()
    end.record()
    cuda_sync()
    return (
        float(start.elapsed_time(end)),
        int(torch.cuda.max_memory_allocated()),
        int(torch.cuda.max_memory_reserved()),
    )


def robust_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "samples": []}
    med = statistics.median(values)
    sorted_values = sorted(values)
    q1 = float(np.quantile(sorted_values, 0.25))
    q3 = float(np.quantile(sorted_values, 0.75))
    return {
        "count": len(values),
        "minimum": min(values),
        "median": med,
        "maximum": max(values),
        "mean": statistics.fmean(values),
        "iqr": q3 - q1,
        "samples": values,
    }


def bootstrap_median_ci(values: list[float], *, seed: int = 2026, resamples: int = 4000) -> dict[str, float | int]:
    if not values:
        return {"low": math.nan, "median": math.nan, "high": math.nan, "resamples": 0}
    data = np.asarray(values, dtype=np.float64)
    if data.size == 1:
        value = float(data[0])
        return {"low": value, "median": value, "high": value, "resamples": 1}
    rng = np.random.default_rng(seed)
    samples = np.median(data[rng.integers(0, data.size, size=(resamples, data.size))], axis=1)
    return {
        "low": float(np.quantile(samples, 0.025)),
        "median": float(np.median(data)),
        "high": float(np.quantile(samples, 0.975)),
        "resamples": int(resamples),
    }


def randomized_cuda_benchmark(
    functions: dict[str, Callable[[], Any]],
    *,
    baseline: str,
    warmups: int = 10,
    repeats: int = 30,
    seed: int = 2026,
) -> dict[str, Any]:
    if baseline not in functions:
        raise KeyError(f"baseline {baseline!r} is not present")
    for fn in functions.values():
        for _ in range(max(0, warmups)):
            fn()
    cuda_sync()
    rng = random.Random(seed)
    names = list(functions)
    timings = {name: [] for name in names}
    allocated = {name: [] for name in names}
    reserved = {name: [] for name in names}
    orders: list[list[str]] = []
    for _ in range(max(1, repeats)):
        order = names[:]
        rng.shuffle(order)
        orders.append(order[:])
        for name in order:
            elapsed_ms, peak_allocated, peak_reserved = cuda_event_ms(functions[name])
            timings[name].append(elapsed_ms)
            allocated[name].append(float(peak_allocated))
            reserved[name].append(float(peak_reserved))
    base = timings[baseline]
    speedups = {}
    for name in names:
        ratios = [b / c for b, c in zip(base, timings[name]) if c > 0]
        speedups[name] = {
            "summary": robust_summary(ratios),
            "bootstrap_median_95pct": bootstrap_median_ci(ratios, seed=seed + len(name)),
        }
    return {
        "baseline": baseline,
        "warmups": int(warmups),
        "repeats": int(repeats),
        "orders": orders,
        "timings_ms": {name: robust_summary(values) for name, values in timings.items()},
        "peak_allocated_bytes": {name: robust_summary(values) for name, values in allocated.items()},
        "peak_reserved_bytes": {name: robust_summary(values) for name, values in reserved.items()},
        "speedups": speedups,
    }
