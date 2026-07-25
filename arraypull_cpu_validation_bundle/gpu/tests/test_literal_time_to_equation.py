from __future__ import annotations

import dataclasses
import hashlib
import json

import arraypull as ap
import pytest
from arraypull.search import verify_exact_recovery
from gpu.benchmarks.literal_time_to_equation import (
    REQUIRED_RECOVERY_PHASES,
    DeploymentMode,
    SearchPhase,
    WorkerTimeline,
    emit_verified_equation,
    replay_serialized_equation,
    run_literal_request,
    validate_literal_timing,
)


class _SequenceClock:
    def __init__(self, values: list[int]) -> None:
        self._values = iter(values)

    def __call__(self) -> int:
        return next(self._values)


def _recovery_case():
    target = ap.NativeExpressionIR.from_postfix(
        ["a", "x", "mul", "b", "add"],
        variables=("x",),
        parameters=("a", "b"),
    )
    candidate = ap.NativeExpressionIR.from_postfix(
        ["p0", "x", "mul", "p1", "add"],
        variables=("x",),
        parameters=("p0", "p1"),
    )
    candidate_parameters = [2.0, 0.5]
    target_parameters = [2.0, 0.5]
    heldout_inputs = [[-1.0], [0.0], [0.75]]
    extrapolation_inputs = [[-10.0], [12.0]]
    audit = verify_exact_recovery(
        candidate,
        target,
        candidate_parameters=candidate_parameters,
        target_parameters=target_parameters,
        heldout_inputs=heldout_inputs,
        extrapolation_inputs=extrapolation_inputs,
        absolute_tolerance=1.0e-30,
        relative_tolerance=1.0e-30,
        precision_digits=70,
    )
    return {
        "candidate": candidate,
        "target": target,
        "candidate_parameters": candidate_parameters,
        "target_parameters": target_parameters,
        "heldout_inputs": heldout_inputs,
        "extrapolation_inputs": extrapolation_inputs,
        "recovery_audit": audit,
    }


def _completed_worker(tmp_path):
    second = 1_000_000_000
    recovery = _recovery_case()
    timeline = WorkerTimeline(
        clock_ns=_SequenceClock(
            [
                second + 10_000_000,
                second + 100_000_000,
                second + 200_000_000,
                second + 300_000_000,
                second + 400_000_000,
                second + 450_000_000,
                second + 500_000_000,
                second + 600_000_000,
                second + 700_000_000,
                second + 800_000_000,
                second + 870_000_000,
            ]
        )
    )
    with timeline.phase(REQUIRED_RECOVERY_PHASES[0]):
        pass
    timeline.record_generated_candidate("candidate-7")
    for phase in REQUIRED_RECOVERY_PHASES[1:5]:
        with timeline.phase(phase):
            pass
    timeline.convert_candidate(
        "candidate-7",
        recovery["candidate"],
        recovery["candidate_parameters"],
    )
    for phase in REQUIRED_RECOVERY_PHASES[6:8]:
        with timeline.phase(phase):
            pass
    serialized = emit_verified_equation(
        timeline,
        tmp_path / "recovery",
        candidate_id="candidate-7",
        lineage={
            "tokens": ["p0", "x", "mul", "p1", "add"],
            "parent_ids": ["candidate-2"],
        },
        **recovery,
    )
    return timeline.finish(serialized)


def test_supervisor_owns_literal_clock_and_serialization_is_verified(
    tmp_path,
) -> None:
    worker = _completed_worker(tmp_path)
    second = 1_000_000_000

    result = run_literal_request(
        lambda: worker,
        deployment_mode=DeploymentMode.PERSISTENT_CACHE_HIT_NEW_PROCESS,
        supervisor_clock_ns=_SequenceClock([second, second + 900_000_000]),
    )

    validate_literal_timing(result)
    assert result.deployment_mode == (DeploymentMode.PERSISTENT_CACHE_HIT_NEW_PROCESS)
    assert result.time_to_candidate == pytest.approx(0.1)
    assert result.time_to_verified_equation == pytest.approx(0.9)
    assert result.worker_elapsed_seconds == pytest.approx(0.86)
    assert result.supervisor_worker_discrepancy == pytest.approx(0.04 / 0.9)
    assert result.discrepancy_gate_passed
    assert result.result.expression == "2.0*x + 0.5"
    assert [phase.name for phase in result.phases] == list(REQUIRED_RECOVERY_PHASES)
    assert sum(
        phase.duration_seconds for phase in result.supervisor_phases
    ) == pytest.approx(result.supervisor_elapsed_seconds)
    assert sum(phase.duration_seconds for phase in result.phases) == (
        pytest.approx(result.worker_elapsed_seconds)
    )

    for reference in (
        result.result.lineage,
        result.result.recovery_audit,
        result.result.recovery_binding,
        result.result.recovered_equation,
    ):
        payload = tmp_path / "recovery" / reference.path.split("/")[-1]
        assert payload.exists()
        assert hashlib.sha256(payload.read_bytes()).hexdigest() == (reference.sha256)
        json.loads(payload.read_text(encoding="utf-8"))
    binding = json.loads(
        (tmp_path / "recovery" / "recovery_binding.json").read_text(encoding="utf-8")
    )
    assert binding["derived_expression"] == result.result.expression
    assert binding["candidate_ir"]["topology_hash"]
    assert binding["target_ir"]["topology_hash"]
    assert binding["candidate_parameters"] == [2.0, 0.5]
    assert binding["heldout_inputs"] == [[-1.0], [0.0], [0.75]]
    assert binding["extrapolation_inputs"] == [[-10.0], [12.0]]
    assert replay_serialized_equation(result.result).exact_recovery


def test_missing_decision_phase_cannot_be_reported(tmp_path) -> None:
    recovery = _recovery_case()
    timeline = WorkerTimeline(
        clock_ns=_SequenceClock([100, 110, 120, 130, 140, 150, 160, 170, 180, 190])
    )
    phases = [
        phase
        for phase in REQUIRED_RECOVERY_PHASES
        if phase != SearchPhase.CANDIDATE_SCORING
    ]
    with timeline.phase(phases[0]):
        pass
    timeline.record_generated_candidate("missing-score")
    for phase in phases[1:4]:
        with timeline.phase(phase):
            pass
    timeline.convert_candidate(
        "missing-score",
        recovery["candidate"],
        recovery["candidate_parameters"],
    )
    for phase in phases[5:]:
        with timeline.phase(phase):
            pass

    with pytest.raises(ValueError, match="candidate_scoring"):
        timeline.finish(
            dataclasses.replace(
                _completed_worker(tmp_path).result,
                candidate_id="missing-score",
            )
        )


def test_supervisor_worker_discrepancy_gate_is_enforceable(tmp_path) -> None:
    worker = _completed_worker(tmp_path)

    with pytest.raises(RuntimeError, match="timing discrepancy"):
        run_literal_request(
            lambda: worker,
            deployment_mode=DeploymentMode.COLD_FRESH_PROCESS,
            supervisor_clock_ns=_SequenceClock([1_000_000_000, 2_500_000_000]),
            enforce_discrepancy_gate=True,
        )


def test_supervisor_rejects_tampered_serialization_before_stopping_clock(
    tmp_path,
) -> None:
    worker = _completed_worker(tmp_path)
    recovered = tmp_path / "recovery" / "recovered_equation.json"
    recovered.write_text('{"verified": true}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="artifact size changed"):
        run_literal_request(
            lambda: worker,
            deployment_mode=DeploymentMode.WARM_LONG_LIVED_SERVICE,
            supervisor_clock_ns=_SequenceClock([1_000_000_000]),
        )


def test_serialization_rejects_an_audit_for_a_different_candidate(
    tmp_path,
) -> None:
    recovery = _recovery_case()
    wrong_candidate = ap.NativeExpressionIR.from_postfix(
        ["x"],
        variables=("x",),
        parameters=(),
    )
    timeline = WorkerTimeline()
    timeline.measure(SearchPhase.CANDIDATE_GENERATION, lambda: None)
    timeline.record_generated_candidate("wrong-candidate")
    for phase in (
        SearchPhase.CANDIDATE_SCORING,
        SearchPhase.CANDIDATE_SELECTION,
        SearchPhase.CONSTANT_REFINEMENT,
        SearchPhase.SEARCH_PROPAGATION,
    ):
        timeline.measure(phase, lambda: None)
    timeline.convert_candidate("wrong-candidate", wrong_candidate, ())
    timeline.measure(SearchPhase.HELDOUT_CHECK, lambda: None)
    timeline.measure(SearchPhase.EXTRAPOLATION_CHECK, lambda: None)

    with pytest.raises(ValueError, match="does not match deterministic replay"):
        emit_verified_equation(
            timeline,
            tmp_path / "wrong",
            candidate_id="wrong-candidate",
            candidate=wrong_candidate,
            target=recovery["target"],
            candidate_parameters=(),
            target_parameters=recovery["target_parameters"],
            heldout_inputs=recovery["heldout_inputs"],
            extrapolation_inputs=recovery["extrapolation_inputs"],
            lineage={"tokens": ["x"]},
            recovery_audit=recovery["recovery_audit"],
        )
