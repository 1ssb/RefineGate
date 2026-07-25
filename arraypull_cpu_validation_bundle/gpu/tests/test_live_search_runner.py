from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from arraypull.search import SearchGrammar, SearchLimits
from gpu.benchmarks import live_search


def _trajectory_entry(
    generation: int,
    *,
    population: int,
    accounted_seconds: float,
    recovered: bool = False,
) -> dict[str, Any]:
    candidates = population * (generation + 1)
    return {
        "generation": generation,
        "candidates_generated": candidates,
        "cumulative_full_refinements": 2 * (generation + 1),
        "cumulative_recovered": recovered,
        "generation_to_first_recovery": generation if recovered else None,
        "candidates_to_first_recovery": candidates if recovered else None,
        "seconds_to_first_recovery": (
            accounted_seconds if recovered else None
        ),
        "best_heldout_relative_rmse": 0.01 * (generation + 1),
        "best_extrapolation_relative_rmse": 0.02 * (generation + 1),
        "best_complexity": 5 + generation,
        "correct_structure_candidates": generation,
        "correct_lineage_candidates": generation + 1,
        "decision_accounted_seconds": accounted_seconds,
    }


def test_budget_summaries_extract_candidate_and_wall_checkpoints() -> None:
    search = {
        "population": 8,
        "candidate_budget_generations": 3,
        "wall_time_budget_seconds": 2.5,
    }
    trajectory = [
        _trajectory_entry(
            0,
            population=8,
            accounted_seconds=1.0,
        ),
        _trajectory_entry(
            1,
            population=8,
            accounted_seconds=2.0,
            recovered=True,
        ),
        _trajectory_entry(
            2,
            population=8,
            accounted_seconds=3.0,
            recovered=True,
        ),
    ]

    candidate, wall = live_search._budget_summaries(
        trajectory,
        search,
        compile_seconds=0.5,
    )

    assert candidate["budget"] == pytest.approx(24.0)
    assert candidate["generations_completed"] == 3
    assert candidate["candidates_generated"] == 24
    assert candidate["accounted_seconds"] == pytest.approx(3.0)
    assert candidate["compile_seconds"] == pytest.approx(0.5)

    assert wall["budget"] == pytest.approx(2.5)
    assert wall["generations_completed"] == 2
    assert wall["candidates_generated"] == 16
    assert wall["recovered"] is True
    assert wall["candidates_to_first_recovery"] == 16
    assert wall["accounted_seconds"] == pytest.approx(2.0)


def test_wall_checkpoint_is_empty_when_compile_exceeds_budget() -> None:
    search = {
        "population": 4,
        "candidate_budget_generations": 2,
        "wall_time_budget_seconds": 1.0,
    }
    trajectory = [
        _trajectory_entry(
            0,
            population=4,
            accounted_seconds=5.5,
        ),
        _trajectory_entry(
            1,
            population=4,
            accounted_seconds=6.0,
            recovered=True,
        ),
    ]

    candidate, wall = live_search._budget_summaries(
        trajectory,
        search,
        compile_seconds=5.0,
    )

    assert candidate["generations_completed"] == 2
    assert candidate["candidates_generated"] == 8
    assert candidate["recovered"] is True
    assert wall == live_search._empty_budget_summary(1.0, 5.0)
    assert wall["accounted_seconds"] > wall["budget"]


@pytest.mark.parametrize(
    ("arm", "expected_seconds", "policy_fragment"),
    [
        ("raw_loss", 0.0, "noncompiled PyTorch"),
        ("one_adam", 0.0, "noncompiled PyTorch"),
        ("xla_gn", 1.25, "matched-XLA"),
        ("arraypull_cold", 4.5, "ArrayPull/Triton"),
        ("arraypull_cached", 0.0, "cache contract"),
        ("hybrid_arraypull_xla", 0.0, "cache contract"),
    ],
)
def test_compile_charge_policy_by_arm(
    arm: str,
    expected_seconds: float,
    policy_fragment: str,
) -> None:
    seconds, policy = live_search._compile_charge(
        arm,
        {
            "xla_population_one_step_seconds": 1.25,
            "arraypull_population_seconds": 4.5,
        },
    )

    assert seconds == pytest.approx(expected_seconds)
    assert policy_fragment in policy


def test_quick_configuration_applies_only_approved_overrides() -> None:
    cfg = OmegaConf.create(
        {
            "search": {
                "quick": True,
                "seed": 101,
                "population": 256,
                "candidate_budget_generations": 16,
                "arms": ["raw_loss", "xla_gn"],
                "parameter_slots": 4,
                "complexity_weight": 1.0e-7,
                "cache_contract": {"arraypull_cached": "declared"},
            },
            "refinement": {
                "full_steps": 32,
                "acceptance_threshold": 1.0e-4,
            },
            "quick": {
                "population": 8,
                "candidate_budget_generations": 2,
                "full_steps": 3,
                "seed": -1,
                "arms": ["arraypull_cached"],
                "parameter_slots": 99,
                "complexity_weight": 1.0,
                "cache_contract": {"arraypull_cached": "tampered"},
                "unexpected": "must not leak",
            },
        }
    )

    search, refinement = live_search._active_configuration(cfg)

    assert search["quick"] is True
    assert search["population"] == 8
    assert search["candidate_budget_generations"] == 2
    assert refinement["full_steps"] == 3
    assert search["seed"] == 101
    assert search["arms"] == ["raw_loss", "xla_gn"]
    assert search["parameter_slots"] == 4
    assert search["complexity_weight"] == pytest.approx(1.0e-7)
    assert search["cache_contract"] == {
        "arraypull_cached": "declared"
    }
    assert "unexpected" not in search
    assert cfg.search.population == 256
    assert cfg.refinement.full_steps == 32


def test_main_initializes_with_target_agnostic_random_population(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config_directory = (
        Path(live_search.__file__).resolve().parent / "config"
    )
    with initialize_config_dir(
        version_base=None,
        config_dir=str(config_directory),
    ):
        cfg = compose(config_name="live_search_quick")

    calls: list[dict[str, Any]] = []
    sentinel_population = (object(),)

    def fake_random_initial_population(
        grammar: SearchGrammar,
        limits: SearchLimits,
        *,
        population_size: int,
        seed: int,
    ) -> tuple[object, ...]:
        calls.append(
            {
                "grammar": grammar,
                "limits": limits,
                "population_size": population_size,
                "seed": seed,
            }
        )
        return sentinel_population

    class InitializationObserved(Exception):
        pass

    def stop_after_initialization(
        population: tuple[object, ...],
        *_args: Any,
        **_kwargs: Any,
    ) -> None:
        assert population is sentinel_population
        raise InitializationObserved

    monkeypatch.setattr(
        live_search.torch.cuda,
        "is_available",
        lambda: True,
    )
    monkeypatch.setattr(live_search, "ROOT", tmp_path)
    monkeypatch.setattr(
        live_search,
        "utc_stamp",
        lambda _suffix: "synthetic-live-search",
    )
    monkeypatch.setattr(
        live_search,
        "_build_problem",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        live_search,
        "random_initial_population",
        fake_random_initial_population,
    )
    monkeypatch.setattr(
        live_search,
        "_population_batch",
        stop_after_initialization,
    )

    with pytest.raises(InitializationObserved):
        live_search.main.__wrapped__(cfg)

    assert len(calls) == 1
    call = calls[0]
    assert isinstance(call["grammar"], SearchGrammar)
    assert isinstance(call["limits"], SearchLimits)
    assert call["limits"].max_depth == 2
    assert call["limits"].max_nodes == 12
    assert call["population_size"] == 32
    assert call["seed"] == 20260729
