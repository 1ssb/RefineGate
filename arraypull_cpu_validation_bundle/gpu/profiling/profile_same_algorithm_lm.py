#!/usr/bin/env python
"""Profile one same-algorithm LM runtime from a resolved Hydra config."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from gpu.benchmarks.same_algorithm_lm import _jax_run, _make_problem, _torch_run


def _lm_options(cfg: DictConfig) -> dict[str, Any]:
    return OmegaConf.to_container(cfg.lm, resolve=True)  # type: ignore[return-value]


def _run_arraypull(
    cfg: DictConfig,
    forest,
    X: torch.Tensor,
    target: torch.Tensor,
    initial: torch.Tensor,
) -> None:
    for _ in range(int(cfg.profile.warmup_fits)):
        _torch_run(
            forest,
            X,
            target,
            initial,
            steps=int(cfg.problem.steps),
            implementation="fused",
            lm_options=_lm_options(cfg),
        )
    torch.cuda.cudart().cudaProfilerStart()
    torch.cuda.nvtx.range_push(str(cfg.profile.capture_range))
    try:
        for _ in range(int(cfg.profile.measured_fits)):
            _torch_run(
                forest,
                X,
                target,
                initial,
                steps=int(cfg.problem.steps),
                implementation="fused",
                lm_options=_lm_options(cfg),
            )
    finally:
        torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()


def _run_jax(
    cfg: DictConfig,
    X: torch.Tensor,
    target: torch.Tensor,
    initial: torch.Tensor,
) -> None:
    for _ in range(int(cfg.profile.warmup_fits)):
        _jax_run(
            family=str(cfg.problem.family),
            X=X,
            target=target,
            initial=initial,
            steps=int(cfg.problem.steps),
            lm_options=_lm_options(cfg),
            alpha=float(cfg.problem.alpha),
        )
    torch.cuda.cudart().cudaProfilerStart()
    torch.cuda.nvtx.range_push(str(cfg.profile.capture_range))
    try:
        for _ in range(int(cfg.profile.measured_fits)):
            _jax_run(
                family=str(cfg.problem.family),
                X=X,
                target=target,
                initial=initial,
                steps=int(cfg.problem.steps),
                lm_options=_lm_options(cfg),
                alpha=float(cfg.problem.alpha),
            )
    finally:
        torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()


@hydra.main(
    version_base=None,
    config_path="../benchmarks/config",
    config_name="profile_same_algorithm_arraypull",
)
def main(cfg: DictConfig) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for LM profiling")

    torch.manual_seed(int(cfg.problem.seed))
    forest, X, target, initial, _true_parameter = _make_problem(
        family=str(cfg.problem.family),
        programs=int(cfg.problem.programs),
        samples=int(cfg.problem.samples),
        parameter_slots=int(cfg.problem.parameter_slots),
        noise=float(cfg.problem.noise),
        seed=int(cfg.problem.seed),
        alpha=float(cfg.problem.alpha),
    )

    runtime = str(cfg.profile.runtime)
    if runtime == "arraypull_fused_lm":
        _run_arraypull(cfg, forest, X, target, initial)
    elif runtime == "jax_jit_lm":
        _run_jax(cfg, X, target, initial)
    else:
        raise ValueError(f"unsupported profile runtime {runtime!r}")

    torch.cuda.synchronize()
    print(OmegaConf.to_yaml(cfg, resolve=True))


if __name__ == "__main__":
    main()
