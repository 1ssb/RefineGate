from __future__ import annotations

from collections.abc import Callable

import pytest

from refinegate.features import ProbeObservation, build_pool_features
from refinegate.oracle_fit import OracleFitResult
from refinegate.trajectory import CandidateRecord


@pytest.fixture
def candidate_factory() -> Callable[..., CandidateRecord]:
    def make(
        index: int,
        *,
        raw_loss: float | None = None,
        selection_event_id: str = "generation-0",
    ) -> CandidateRecord:
        return CandidateRecord(
            candidate_id=f"c{index:02d}",
            task_id="task",
            run_id="run",
            seed=17,
            generation=0,
            selection_event_id=selection_event_id,
            expression=f"p0*x0 + {index}",
            structure_key="p0*x0 + C",
            initial_constants=(1.0,),
            raw_loss=(0.01 + index * 0.001 if raw_loss is None else raw_loss),
            survived=index < 2,
            complexity=3.0 + index,
            parent_ids=() if index < 2 else ("c00",),
            parameter_count=1,
        )

    return make


@pytest.fixture
def replay_fixture(candidate_factory):
    records = [
        candidate_factory(
            index,
            raw_loss=({0: 0.010, 1: 0.020, 2: 0.021, 3: 0.022}.get(index, 0.1 + index)),
        )
        for index in range(20)
    ]
    probes = {}
    for record in records:
        lookahead = record.raw_loss
        if record.candidate_id == "c02":
            lookahead = 0.005
        elif record.candidate_id == "c03":
            lookahead = 0.006
        probes[record.candidate_id] = ProbeObservation(
            candidate_id=record.candidate_id,
            probe_id="curvsift-fp64-v1",
            probe_config_sha256="d" * 64,
            precision_bits=64,
            lookahead_loss=lookahead,
            predicted_reduction=(0.1 if record.candidate_id in {"c02", "c03"} else 0.0),
            actual_reduction=(0.1 if record.candidate_id in {"c02", "c03"} else 0.0),
            gain_ratio=1.0,
            gradient_norm=1.0,
            condition_number=10.0,
            domain_valid=True,
            numerical_uncertainty=0.0,
            wall_time_seconds=0.001,
        )
    features = build_pool_features(records, probes, selection_fraction=0.10)
    oracle = {}
    for index, record in enumerate(records):
        fitted_loss = 2.0 + index
        if index == 0:
            fitted_loss = 1.0
        elif index == 1:
            fitted_loss = 1.1
        elif index == 2:
            fitted_loss = 0.001
        elif index == 3:
            fitted_loss = 0.002
        oracle[record.candidate_id] = OracleFitResult(
            candidate_id=record.candidate_id,
            status="succeeded",
            fitted_loss=fitted_loss,
            fitted_constants=(1.0,),
            wall_time_seconds=0.1,
            fitter_id="test-oracle",
            fitter_config_sha256="a" * 64,
        )
    return records, probes, features, oracle
