#!/usr/bin/env python3
"""Run the mandatory pre-instrumentation host-selection semantics audit."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from refinegate.symbolicregression_events import (  # noqa: E402
    audit_tournament_protocol,
)

EXPECTED_PYSR_VERSION = "1.5.10"
EXPECTED_BACKEND_VERSION = "1.11.3"
EXPECTED_BACKEND_COMMIT = "c3a974d8dfebf3ead2413fc670d9b86ef4a1c414"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(rendered)
        temporary = Path(handle.name)
    temporary.replace(path)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    temporary.replace(path)


def _git_head(path: Path) -> str:
    return subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _project_version(project_toml: Path) -> str:
    for line in project_toml.read_text(encoding="utf-8").splitlines():
        if line.startswith("version = "):
            return line.split('"', 2)[1]
    raise RuntimeError(f"version missing from {project_toml}")


def _pysr_default(source: Path, parameter: str) -> Any:
    tree = ast.parse(source.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name != "PySRRegressor":
            continue
        for child in node.body:
            if not isinstance(child, ast.FunctionDef) or child.name != "__init__":
                continue
            arguments = child.args.args + child.args.kwonlyargs
            positional_defaults = [None] * (
                len(child.args.args) - len(child.args.defaults)
            ) + list(child.args.defaults)
            defaults = positional_defaults + list(child.args.kw_defaults)
            for argument, default in zip(arguments, defaults, strict=True):
                if argument.arg == parameter and default is not None:
                    return ast.literal_eval(default)
    raise RuntimeError(f"unable to find PySRRegressor default for {parameter}")


def _require_fragments(path: Path, fragments: tuple[str, ...]) -> None:
    source = path.read_text(encoding="utf-8")
    missing = [fragment for fragment in fragments if fragment not in source]
    if missing:
        raise RuntimeError(f"{path} lacks required source evidence: {missing}")


def run_audit(repository: Path, output_directory: Path) -> dict[str, Any]:
    checkout = repository / ".external" / "SymbolicRegression.jl"
    project = checkout / "Project.toml"
    population_source = checkout / "src" / "Population.jl"
    evolution_source = checkout / "src" / "RegularizedEvolution.jl"
    iteration_source = checkout / "src" / "SingleIteration.jl"

    if _git_head(checkout) != EXPECTED_BACKEND_COMMIT:
        raise RuntimeError("SymbolicRegression checkout is not at the frozen commit")
    if _project_version(project) != EXPECTED_BACKEND_VERSION:
        raise RuntimeError("SymbolicRegression checkout has the wrong version")
    if importlib.metadata.version("pysr") != EXPECTED_PYSR_VERSION:
        raise RuntimeError("PySR is not at the frozen version")

    pysr_source = Path(
        importlib.metadata.distribution("pysr").locate_file("pysr/sr.py")
    )
    tournament_size = int(_pysr_default(pysr_source, "tournament_selection_n"))
    if tournament_size != 15:
        raise RuntimeError("PySR's native tournament-size default is not 15")

    _require_fragments(
        population_source,
        (
            "StatsBase.sample(pop.members, options.tournament_selection_n; "
            "replace=false)",
            "sample = sample_pop(pop, options)",
            "return copy(_best_of_sample(",
        ),
    )
    _require_fragments(
        evolution_source,
        (
            "n_evol_cycles = ceil(Int, pop.n / options.tournament_selection_n)",
            "allstar = best_of_sample(pop, running_search_statistics, options)",
            "pop.members[oldest] = baby",
        ),
    )
    _require_fragments(
        iteration_source,
        (
            "for temperature in all_temperatures",
            "pop, tmp_num_evals = reg_evol_cycle(",
        ),
    )

    audit = audit_tournament_protocol(
        population_size=32,
        tournament_size=tournament_size,
        cycles_per_iteration=2,
        iterations=3,
    )
    source_hashes = {
        str(path.relative_to(checkout)): _sha256(path)
        for path in (
            project,
            population_source,
            evolution_source,
            iteration_source,
        )
    }
    source_hashes["pysr/sr.py"] = _sha256(pysr_source)

    semantics = {
        "schema_version": 1,
        "study_id": "refinegate_offline_replay_v1",
        "status": "failed",
        "decision": audit.failure_code,
        "pysr_version": EXPECTED_PYSR_VERSION,
        "symbolic_regression_version": EXPECTED_BACKEND_VERSION,
        "symbolic_regression_git_commit": EXPECTED_BACKEND_COMMIT,
        "host_event_type": "parent_tournament",
        "source_sha256": source_hashes,
        "frozen_search_configuration": {
            "niterations": 3,
            "population_size": 32,
            "ncycles_per_iteration": 2,
            "tournament_selection_n": tournament_size,
        },
        "audit": audit.to_dict(),
        "proof": {
            "native_pool_is_direct_competition": True,
            "native_pool_size": tournament_size,
            "native_pool_size_at_least_ten": tournament_size >= 10,
            "sampling_without_replacement_scope": "within_one_tournament_only",
            "sampling_restarts_for_each_host_decision": True,
            "children_replace_oldest_without_unique_pool_assignment": True,
            "minimum_memberships_per_iteration": audit.memberships_per_iteration,
            "maximum_distinct_host_identities_per_iteration": (
                audit.maximum_distinct_host_candidates_per_iteration
            ),
            "pigeonhole_duplicate_within_iteration": (
                audit.repeated_host_candidate_identity_is_guaranteed
            ),
        },
        "forbidden_workarounds": [
            "prefixing repeated observations with synthetic occurrence identities",
            "combining unrelated tournaments",
            "grouping candidates by generation",
        ],
    }
    passivity = {
        "schema_version": 1,
        "status": "not_run",
        "qualification_passed": False,
        "paired_runs_completed": 0,
        "paired_runs_expected": 8,
        "passivity_proven": False,
        "reason": "mandatory host-selection semantics hard stop occurred first",
        "blocking_failure": audit.failure_code,
    }
    reconstruction = {
        "schema_version": 1,
        "status": "not_run",
        "qualification_passed": False,
        "candidate_count": 0,
        "raw_loss_reproductions": 0,
        "reason": "mandatory host-selection semantics hard stop occurred first",
        "blocking_failure": audit.failure_code,
    }
    decision = {
        "schema_version": 1,
        "study_id": "refinegate_offline_replay_v1",
        "decision": audit.failure_code,
        "qualification_passed": False,
        "passivity_qualification_run": False,
        "selection_semantics_passed": False,
        "reconstruction_qualification_run": False,
        "blocking_failures": [audit.failure_code],
        "result_bearing_capture_authorized": False,
        "reason": (
            "Native parent tournaments reuse host candidate identities across "
            "decisions and do not assign every generated child to exactly one pool."
        ),
        "selection_semantics_sha256": "",
    }

    _write_json(output_directory / "selection_semantics.json", semantics)
    decision["selection_semantics_sha256"] = _sha256(
        output_directory / "selection_semantics.json"
    )
    _write_json(output_directory / "passivity.json", passivity)
    _write_json(output_directory / "reconstruction.json", reconstruction)
    _write_json(repository / "QUALIFICATION_DECISION.json", decision)

    report = f"""# RefineGate v1 qualification report

## Decision

`{audit.failure_code}`

Qualification did not proceed to paired sink-on/sink-off execution. The
mandatory host-selection semantics audit failed first.

## Native-host evidence

PySR {EXPECTED_PYSR_VERSION} uses SymbolicRegression.jl
{EXPECTED_BACKEND_VERSION} at commit `{EXPECTED_BACKEND_COMMIT}`. Its native
parent decision samples {tournament_size} members without replacement inside
one tournament. With the frozen population size 32 and two evolution cycles,
the host makes at least {audit.minimum_tournaments_per_iteration} tournaments
per iteration and observes {audit.memberships_per_iteration} memberships.

Even the identity-maximizing crossover branch can expose at most
{audit.maximum_distinct_host_candidates_per_iteration} distinct host candidate
identities during that iteration. Therefore at least one identity must occur
in multiple native decisions. Generated children replace the oldest population
member directly and may be selected by zero, one, or multiple later
tournaments; the host provides no exact-one pool assignment.

Renaming repeated observations with selection-event-prefixed IDs would conceal
the host identity reuse. Combining tournaments or grouping a generation would
manufacture a RefineGate pool. Protocol v1 forbids all three.

## Qualification stages

- Native selection semantics: failed.
- Passive sink comparison: not run (0/8 paired runs).
- Expression reconstruction: not run (0 candidates).
- Result-bearing capture: not authorized.

The hard-stop mapping is `STOP_OFFLINE`.
"""
    _write_text(repository / "QUALIFICATION_REPORT.md", report)
    return decision


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("results/refinegate/v1/qualification"),
    )
    args = parser.parse_args()
    decision = run_audit(
        args.repository.resolve(),
        args.output_directory.resolve(),
    )
    print(json.dumps(decision, indent=2, sort_keys=True, allow_nan=False))
    return 0 if decision["qualification_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
