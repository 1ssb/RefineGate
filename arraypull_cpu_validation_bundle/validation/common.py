"""Shared utilities for the independent ArrayPull/EML CPU validation harness."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import importlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np


@dataclasses.dataclass
class Check:
    suite: str
    name: str
    passed: bool
    metric: float | int | str | None = None
    threshold: float | int | str | None = None
    details: dict[str, Any] = dataclasses.field(default_factory=dict)


class Ledger:
    """Collect machine-readable checks without allowing silent failures."""

    def __init__(self) -> None:
        self.checks: list[Check] = []

    def add(
        self,
        suite: str,
        name: str,
        passed: bool,
        metric: float | int | str | None = None,
        threshold: float | int | str | None = None,
        **details: Any,
    ) -> None:
        self.checks.append(
            Check(
                suite=suite,
                name=name,
                passed=bool(passed),
                metric=metric,
                threshold=threshold,
                details=details,
            )
        )

    def extend(self, checks: Iterable[Check]) -> None:
        self.checks.extend(checks)

    def summary(self) -> dict[str, Any]:
        suites: dict[str, dict[str, int]] = {}
        for check in self.checks:
            row = suites.setdefault(check.suite, {"passed": 0, "total": 0})
            row["passed"] += int(check.passed)
            row["total"] += 1
        passed = sum(int(c.passed) for c in self.checks)
        return {
            "passed": passed,
            "total": len(self.checks),
            "suites": suites,
            "failures": [dataclasses.asdict(c) for c in self.checks if not c.passed],
            "checks": [dataclasses.asdict(c) for c in self.checks],
        }


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _package_version(name: str) -> str | None:
    try:
        module = importlib.import_module(name)
    except Exception:
        return None
    return str(getattr(module, "__version__", "unknown"))


def environment() -> dict[str, Any]:
    affinity: list[int] | None = None
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = sorted(os.sched_getaffinity(0))
        except OSError:
            affinity = None
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": _cpu_model(),
        "logical_cpus": os.cpu_count(),
        "cpu_affinity": affinity,
        "packages": {
            "numpy": np.__version__,
            "scipy": _package_version("scipy"),
            "torch": _package_version("torch"),
            "psutil": _package_version("psutil"),
        },
        "thread_environment": {
            key: os.environ.get(key, "unset")
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        },
    }


def robust_summary(samples: Iterable[float]) -> dict[str, float | int | list[float]]:
    values = [float(x) for x in samples]
    if not values:
        return {"count": 0, "samples": []}
    med = statistics.median(values)
    deviations = [abs(x - med) for x in values]
    return {
        "count": len(values),
        "minimum": min(values),
        "median": med,
        "maximum": max(values),
        "mean": statistics.fmean(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "mad": statistics.median(deviations),
        "samples": values,
    }


def bootstrap_median_ci(
    values: Iterable[float],
    *,
    confidence: float = 0.95,
    resamples: int = 4000,
    seed: int = 2026,
) -> dict[str, float]:
    data = np.asarray(list(values), dtype=np.float64)
    if data.size == 0:
        return {"low": math.nan, "median": math.nan, "high": math.nan}
    if data.size == 1:
        value = float(data[0])
        return {"low": value, "median": value, "high": value}
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, data.size, size=(resamples, data.size))
    boot = np.median(data[indices], axis=1)
    tail = (1.0 - confidence) / 2.0
    return {
        "low": float(np.quantile(boot, tail)),
        "median": float(np.median(data)),
        "high": float(np.quantile(boot, 1.0 - tail)),
    }


def paired_benchmark(
    functions: dict[str, Callable[[], Any]],
    *,
    baseline: str,
    warmups: int,
    repeats: int,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    """Order-randomized paired timing with per-call samples and bootstrap CIs."""
    if baseline not in functions:
        raise KeyError(f"baseline {baseline!r} is not in functions")
    if repeats < 2 or iterations < 1:
        raise ValueError("repeats must be >=2 and iterations must be >=1")

    for fn in functions.values():
        for _ in range(warmups):
            fn()

    names = list(functions)
    samples: dict[str, list[float]] = {name: [] for name in names}
    rng = random.Random(seed)
    for _ in range(repeats):
        order = names[:]
        rng.shuffle(order)
        for name in order:
            fn = functions[name]
            start = time.perf_counter_ns()
            for _ in range(iterations):
                fn()
            elapsed = (time.perf_counter_ns() - start) * 1e-9 / iterations
            samples[name].append(float(elapsed))

    result: dict[str, Any] = {
        "baseline": baseline,
        "warmups": warmups,
        "repeats": repeats,
        "iterations": iterations,
        "timings_seconds": {name: robust_summary(vals) for name, vals in samples.items()},
        "speedups": {},
    }
    base = samples[baseline]
    for name in names:
        ratios = [b / c for b, c in zip(base, samples[name])]
        result["speedups"][name] = {
            "paired_samples": ratios,
            "summary": robust_summary(ratios),
            "bootstrap_median_95pct": bootstrap_median_ci(
                ratios, seed=seed + stable_int(name)
            ),
        }
    return result


def stable_int(text: str) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def finite_difference_directional(
    fn: Callable[[np.ndarray], float | np.ndarray],
    x: np.ndarray,
    direction: np.ndarray,
    *,
    eps: float = 1e-6,
) -> np.ndarray:
    return (
        np.asarray(fn(x + eps * direction), dtype=np.float64)
        - np.asarray(fn(x - eps * direction), dtype=np.float64)
    ) / (2.0 * eps)


def relative_error(actual: Any, expected: Any, floor: float = 1e-12) -> float:
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(expected, dtype=np.float64)
    denom = np.maximum(np.maximum(np.abs(a), np.abs(b)), floor)
    return float(np.max(np.abs(a - b) / denom)) if a.size else 0.0


def maximum_absolute_error(actual: Any, expected: Any) -> float:
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(expected, dtype=np.float64)
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def run_command(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    merged = os.environ.copy()
    if env:
        merged.update(env)
    start = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=str(cwd),
        env=merged,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
        check=False,
    )
    return {
        "command": command,
        "cwd": str(cwd),
        "returncode": completed.returncode,
        "elapsed_seconds": time.perf_counter() - start,
        "output": completed.stdout,
    }


def json_ready(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return json_ready(dataclasses.asdict(value))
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


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_ready(value), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


@contextlib.contextmanager
def numpy_error_state():
    with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
        yield

# ---------------------------------------------------------------------------
# Compatibility API used by the bundle's orchestration and PyTorch suites.
# ---------------------------------------------------------------------------
BUNDLE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BUNDLE_ROOT / "subject"


def configure_threads(threads: int) -> None:
    value = str(max(1, int(threads)))
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[key] = value
    try:
        import torch

        torch.set_num_threads(int(value))
        with contextlib.suppress(RuntimeError):
            torch.set_num_interop_threads(int(value))
    except ImportError:
        pass


def environment_snapshot() -> dict[str, Any]:
    result = environment()
    try:
        import psutil

        result["memory_total_bytes"] = int(psutil.virtual_memory().total)
        result["cpu_physical"] = psutil.cpu_count(logical=False)
    except Exception:
        pass
    try:
        import torch

        result["torch_runtime"] = {
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device_count": int(torch.cuda.device_count()),
            "num_threads": int(torch.get_num_threads()),
            "num_interop_threads": int(torch.get_num_interop_threads()),
            "default_dtype": str(torch.get_default_dtype()),
        }
    except Exception:
        pass
    return result


def json_dump(path: Path, payload: Any) -> None:
    write_json(path, payload)


def json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bootstrap_interval(
    values: Iterable[float],
    *,
    confidence: float = 0.95,
    resamples: int = 4000,
    seed: int = 2026,
    statistic: Callable[[np.ndarray], float] = lambda a: float(np.median(a)),
) -> dict[str, float | int]:
    data = np.asarray(list(values), dtype=np.float64)
    if data.size == 0:
        return {"estimate": math.nan, "low": math.nan, "high": math.nan, "resamples": 0}
    if data.size == 1:
        value = float(data[0])
        return {"estimate": value, "low": value, "high": value, "resamples": 1}
    rng = np.random.default_rng(seed)
    samples = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        sample = data[rng.integers(0, data.size, size=data.size)]
        samples[index] = statistic(sample)
    alpha = (1.0 - confidence) / 2.0
    return {
        "estimate": statistic(data),
        "low": float(np.quantile(samples, alpha)),
        "high": float(np.quantile(samples, 1.0 - alpha)),
        "resamples": int(resamples),
    }


def paired_timings(
    functions: dict[str, Callable[[], Any]],
    *,
    warmups: int,
    repeats: int,
    inner_loops: int = 1,
    seed: int = 2026,
    synchronize: Callable[[], None] | None = None,
) -> dict[str, Any]:
    for fn in functions.values():
        for _ in range(max(0, warmups)):
            fn()
    if synchronize is not None:
        synchronize()
    names = list(functions)
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {name: [] for name in names}
    orders: list[list[str]] = []
    for _ in range(max(1, repeats)):
        order = names[:]
        rng.shuffle(order)
        orders.append(order[:])
        for name in order:
            start = time.perf_counter_ns()
            for _ in range(max(1, inner_loops)):
                functions[name]()
            if synchronize is not None:
                synchronize()
            samples[name].append(
                float((time.perf_counter_ns() - start) * 1e-9 / max(1, inner_loops))
            )
    return {
        "orders": orders,
        "samples_seconds": samples,
        "summaries": {name: robust_summary(values) for name, values in samples.items()},
    }


def paired_ratio_report(
    numerator_samples: Iterable[float],
    denominator_samples: Iterable[float],
    *,
    seed: int = 2026,
) -> dict[str, Any]:
    numerator = list(numerator_samples)
    denominator = list(denominator_samples)
    if len(numerator) != len(denominator):
        raise ValueError("paired samples must have equal length")
    ratios = [a / b for a, b in zip(numerator, denominator) if b > 0]
    return {
        "ratios": ratios,
        "summary": robust_summary(ratios),
        "median_bootstrap_95": bootstrap_interval(ratios, seed=seed),
    }


def geometric_mean(values: Iterable[float]) -> float:
    data = np.asarray([v for v in values if v > 0 and math.isfinite(v)], dtype=np.float64)
    return float(np.exp(np.mean(np.log(data)))) if data.size else math.nan


def extract_last_json(text: str) -> Any:
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            value, end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if text[index + end :].strip() == "":
            return value
    raise ValueError("no terminal JSON object found")
