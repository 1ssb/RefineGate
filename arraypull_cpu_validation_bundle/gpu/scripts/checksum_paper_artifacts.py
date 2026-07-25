#!/usr/bin/env python
"""Checksum the canonical paper artifacts selected by the Hydra evidence config."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hydra
from omegaconf import DictConfig, OmegaConf


def _resolved_config(raw: Path) -> Path:
    return raw.with_name("resolved_config.yaml")


def _live_trace_paths(raw: dict) -> set[Path]:
    records = raw.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("live-search raw evidence has no records")
    paths = [Path(record["trace_artifact"]) for record in records]
    if len(paths) != len(set(paths)):
        raise ValueError("live-search trace artifact paths must be unique")
    return set(paths)


@hydra.main(version_base=None, config_path="../benchmarks/config", config_name="paper_evidence")
def main(cfg: DictConfig) -> None:
    canonical = OmegaConf.to_container(cfg.canonical, resolve=True)
    assert isinstance(canonical, dict)
    raw_paths = [
        *canonical["same_algorithm_runs"],
        canonical["memory_run"],
        canonical["mixed_formula_run"],
        canonical["mixed_formula_memory_run"],
        canonical["ranking_raw"],
        canonical["structural_amortization"],
        canonical["heterogeneous_correctness"],
        canonical["live_search_raw"],
    ]
    relative_paths = {
        Path(canonical["environment"]),
        Path(canonical["environment_validation"]),
        Path(canonical["profile_summary"]),
        Path(canonical["profile_summary"]).with_suffix(".md"),
        Path(canonical["test_report"]),
        Path(cfg.output.evidence),
        Path(cfg.output.decision),
        Path(cfg.output.identity_decision),
        Path("CONSTANT_REFINEMENT_REPORT.md"),
        Path("CURRENT_STATE_AND_FUTURE_WORK.md"),
        Path("PAPER_CLAIM_LEDGER.md"),
        Path("PAPER_EXPERIMENT_PROTOCOL.md"),
        Path("PAPER_READINESS_REPORT.md"),
        Path("PAPER_STORY.md"),
        Path("RANKING_FIDELITY_REPORT.md"),
        Path("RESUMPTION_POINT.md"),
        Path("gpu/GPU_REPORT.md"),
        Path("gpu/environment-paper-py311-cu128.yml"),
        Path("gpu/benchmarks/config/mixed_formula_central.yaml"),
        Path("gpu/benchmarks/config/paper_evidence.yaml"),
        Path("gpu/benchmarks/config/ranking_fidelity.yaml"),
        Path("gpu/benchmarks/config/ranking_fidelity_analysis.yaml"),
        Path("gpu/benchmarks/config/structural_amortization.yaml"),
        Path("gpu/benchmarks/config/heterogeneous_correctness.yaml"),
        Path("gpu/benchmarks/config/live_search.yaml"),
        Path("gpu/benchmarks/config/live_search_quick.yaml"),
        Path("gpu/benchmarks/config/live_search_analysis.yaml"),
        Path("gpu/benchmarks/config/profile_same_algorithm_arraypull.yaml"),
        Path("gpu/benchmarks/config/profile_same_algorithm_jax.yaml"),
        Path("gpu/benchmarks/config/profile_same_algorithm_lm.yaml"),
        Path("gpu/benchmarks/config/same_algorithm_central_2048x2048_right.yaml"),
        Path("gpu/benchmarks/config/same_algorithm_central_2048x512.yaml"),
        Path("gpu/benchmarks/config/same_algorithm_central_8192x512_noise.yaml"),
    }
    live_report = Path("LIVE_SEARCH_REPORT.md")
    if (ROOT / live_report).exists():
        relative_paths.add(live_report)
    for raw in map(Path, raw_paths):
        relative_paths.add(raw)
        relative_paths.add(_resolved_config(raw))
    relative_paths.add(Path(canonical["ranking_analysis"]))
    relative_paths.add(Path(canonical["live_search_analysis"]))
    relative_paths.add(Path(canonical["live_search_decision"]))
    relative_paths.add(Path(canonical["live_search_latest_decision"]))
    ranking_raw = json.loads(
        (ROOT / str(canonical["ranking_raw"])).read_text(encoding="utf-8")
    )
    for record in ranking_raw["records"]:
        relative_paths.add(Path(record["score_artifact"]))
    live_raw = json.loads(
        (ROOT / str(canonical["live_search_raw"])).read_text(encoding="utf-8")
    )
    relative_paths.update(_live_trace_paths(live_raw))

    rows = []
    for relative in sorted(relative_paths):
        path = ROOT / relative
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(f"{digest}  {relative.as_posix()}")
    output = ROOT / str(cfg.output.checksums)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
