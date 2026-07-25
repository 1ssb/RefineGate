from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

import gpu.scripts.build_paper_evidence as paper_evidence
from gpu.scripts.build_paper_evidence import (
    _live_supported_claims,
    _live_timing_scope,
    _live_unsupported_claims,
    _validated_live_search,
)
from gpu.scripts.checksum_paper_artifacts import _live_trace_paths


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "gpu/results/live_search/20260725T121819Z-live_search"
pytestmark = pytest.mark.skipif(
    not RUN.is_dir(),
    reason="canonical evidence is an external artifact; restore it to run this audit",
)


def _read(name: str) -> dict:
    return json.loads((RUN / name).read_text(encoding="utf-8"))


def test_canonical_live_evidence_is_complete_and_consistent() -> None:
    raw = _read("raw.json")
    analysis = _read("paired_analysis.json")
    decision = _read("decision.json")

    evidence = _validated_live_search(raw, analysis, decision)
    trace_paths = _live_trace_paths(raw)

    assert evidence["run_id"] == "20260725T121819Z-live_search"
    assert evidence["record_count"] == 240
    assert len(trace_paths) == 240
    assert all((ROOT / path).is_file() for path in trace_paths)
    assert any(
        "candidate-budget exact recovery" in claim
        for claim in _live_supported_claims(decision)
    )
    assert any(
        "Compile-charged ArrayPull" in claim
        for claim in _live_unsupported_claims(decision)
    )


def test_live_claims_follow_decision_flags() -> None:
    decision = _read("decision.json")
    authorized = copy.deepcopy(decision)
    authorized["arraypull_cold_application_gate_passed"] = True
    authorized["arraypull_equal_time_systems_claim_authorized"] = True

    assert not any(
        "Compile-charged ArrayPull" in claim
        for claim in _live_unsupported_claims(authorized)
    )


def test_explicit_live_timing_scope_overrides_legacy_field() -> None:
    decision = _read("decision.json")
    decision["decision_path_accounted_time_to_equation_measured"] = False
    decision[
        "literal_end_to_end_wall_time_to_equation_measured"
    ] = True

    scope = _live_timing_scope(decision)

    assert not scope["accounted_decision_path_clock_measured"]
    assert scope["literal_end_to_end_wall_time_measured"]
    assert not any(
        "accounted decision-path clock" in claim
        for claim in _live_supported_claims(decision)
    )
    assert not any(
        "literal end-to-end" in claim
        for claim in _live_unsupported_claims(decision)
    )


def test_hydra_configs_resolve_to_the_canonical_live_run() -> None:
    analysis_cfg = OmegaConf.load(
        ROOT / "gpu/benchmarks/config/live_search_analysis.yaml"
    )
    paper_cfg = OmegaConf.load(
        ROOT / "gpu/benchmarks/config/paper_evidence.yaml"
    )

    assert "CANONICAL_RUN" not in str(analysis_cfg.input.raw)
    assert str(analysis_cfg.input.raw) == str(
        paper_cfg.canonical.live_search_raw
    )
    assert str(analysis_cfg.output.analysis) == str(
        paper_cfg.canonical.live_search_analysis
    )
    assert str(analysis_cfg.output.decision) == str(
        paper_cfg.canonical.live_search_decision
    )
    assert str(analysis_cfg.output.latest_decision) == str(
        paper_cfg.canonical.live_search_latest_decision
    )
    assert paper_cfg.observed_scope.structural_search_implemented
    assert paper_cfg.observed_scope.controlled_host_search_measured
    assert (
        paper_cfg.observed_scope
        .decision_path_accounted_time_to_equation_measured
    )
    assert not paper_cfg.observed_scope.time_to_equation_measured
    assert not (
        paper_cfg.observed_scope.mature_symbolic_regression_baseline_included
    )


def test_paper_builder_keeps_live_claims_scoped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = OmegaConf.load(
        ROOT / "gpu/benchmarks/config/paper_evidence.yaml"
    )
    captured: dict[str, dict] = {}
    monkeypatch.setattr(
        paper_evidence,
        "write_json",
        lambda path, payload: captured.__setitem__(str(path), payload),
    )
    monkeypatch.setattr(
        paper_evidence,
        "_update_gpu_gate_decisions",
        lambda _evidence, _decision: None,
    )

    paper_evidence.main.__wrapped__(cfg)

    decision = captured[
        str(ROOT / str(cfg.output.decision))
    ]
    identity = captured[
        str(ROOT / str(cfg.output.identity_decision))
    ]
    evidence = captured[
        str(ROOT / str(cfg.output.evidence))
    ]
    assert evidence["live_search"]["record_count"] == 240
    assert not decision["controlled_host_time_to_equation_measured"]
    assert decision["decision_path_accounted_time_to_equation_measured"]
    assert not decision["time_to_equation_measured"]
    assert decision["time_to_equation_clock_basis"] == "not_measured"
    assert decision["decision_path_time_to_equation_clock_basis"] == (
        "accounted_decision_path"
    )
    assert not decision["literal_end_to_end_wall_time_measured"]
    assert not decision[
        "literal_end_to_end_wall_time_to_equation_measured"
    ]
    assert decision["live_search_application_gate_passed"]
    assert not decision["arraypull_specific_equal_time_claim_authorized"]
    assert not decision["main_track_scientific_gate_passed"]
    assert not identity["time_to_equation_supported"]
    assert not identity["time_to_equation_measured"]
    assert identity["decision_path_accounted_time_to_equation_measured"]
    assert identity["controlled_host_accounted_time_to_equation_supported"]
