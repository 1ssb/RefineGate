"""Passive PySR population snapshots through the documented logger callback."""

from __future__ import annotations

import json
import math
from base64 import b64decode
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOGGER_JULIA_SOURCE = r'''
using Base64
using Logging

if !isdefined(Main, :RefineGatePopulationLogger)
    mutable struct RefineGatePopulationLogger <: SymbolicRegression.AbstractSRLogger
        path::String
        interval::Int
        step::Base.RefValue{Int}
    end

    RefineGatePopulationLogger(path::String, interval::Int) =
        RefineGatePopulationLogger(path, interval, Ref(0))

    SymbolicRegression.get_logger(::RefineGatePopulationLogger) =
        Logging.ConsoleLogger(devnull)

    function SymbolicRegression.logging_callback!(
        logger::RefineGatePopulationLogger;
        state,
        datasets,
        ropt,
        options,
    )
        logger.step[] += 1
        if logger.interval <= 0 || logger.step[] % logger.interval != 0
            return nothing
        end
        open(logger.path, "a") do io
            for (output_index, pops) in enumerate(state.last_pops)
                dataset = datasets[output_index]
                for (population_index, pop) in enumerate(pops)
                    for (member_index, member) in enumerate(pop.members)
                        expression = SymbolicRegression.string_tree(
                            member.tree,
                            options;
                            variable_names=dataset.variable_names,
                            pretty=false,
                        )
                        expression_b64 = base64encode(codeunits(expression))
                        complexity = SymbolicRegression.compute_complexity(
                            member,
                            options,
                        )
                        println(
                            io,
                            "{\"schema_version\":1," *
                            "\"snapshot_step\":" * string(logger.step[]) * "," *
                            "\"num_evals\":" * string(sum(sum, state.num_evals)) * "," *
                            "\"output_index\":" * string(output_index) * "," *
                            "\"population_index\":" * string(population_index) * "," *
                            "\"member_index\":" * string(member_index) * "," *
                            "\"ref\":\"" * string(member.ref) * "\"," *
                            "\"parent\":\"" * string(member.parent) * "\"," *
                            "\"birth\":" * string(member.birth) * "," *
                            "\"loss\":" *
                            (isfinite(member.loss) ? string(member.loss) : "null") *
                            "," *
                            "\"cost\":" *
                            (isfinite(member.cost) ? string(member.cost) : "null") *
                            "," *
                            "\"complexity\":" * string(complexity) * "," *
                            "\"expression_b64\":\"" * expression_b64 * "\"}",
                        )
                    end
                end
            end
            flush(io)
        end
        return nothing
    end
end
'''


@dataclass(frozen=True, slots=True)
class PopulationSnapshot:
    snapshot_step: int
    num_evals: float
    output_index: int
    population_index: int
    member_index: int
    member_ref: str
    parent_ref: str
    birth: int
    loss: float | None
    cost: float | None
    complexity: int
    expression: str

    @property
    def candidate_key(self) -> str:
        return self.member_ref

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> PopulationSnapshot:
        if int(raw.get("schema_version", 0)) != 1:
            raise ValueError("unsupported population snapshot schema")
        num_evals = float(raw["num_evals"])
        if not math.isfinite(num_evals):
            raise ValueError("snapshot evaluation counter must be finite")
        loss = None if raw.get("loss") is None else float(raw["loss"])
        cost = None if raw.get("cost") is None else float(raw["cost"])
        if any(
            value is not None and not math.isfinite(value)
            for value in (loss, cost)
        ):
            raise ValueError("snapshot scores must be finite or null")
        expression = str(raw.get("expression", "")).strip()
        if not expression and raw.get("expression_b64") is not None:
            try:
                expression = b64decode(
                    str(raw["expression_b64"]),
                    validate=True,
                ).decode("utf-8")
            except (UnicodeDecodeError, ValueError) as error:
                raise ValueError("invalid Base64 snapshot expression") from error
        member_ref = str(raw.get("ref", "")).strip()
        if not expression or not member_ref:
            raise ValueError("snapshot expression and ref must not be empty")
        return cls(
            snapshot_step=int(raw["snapshot_step"]),
            num_evals=num_evals,
            output_index=int(raw["output_index"]),
            population_index=int(raw["population_index"]),
            member_index=int(raw["member_index"]),
            member_ref=member_ref,
            parent_ref=str(raw.get("parent", "")),
            birth=int(raw["birth"]),
            loss=loss,
            cost=cost,
            complexity=int(raw["complexity"]),
            expression=expression,
        )


class PopulationSnapshotLoggerSpec:
    """PySR logger spec that only observes and serializes current populations."""

    def __init__(
        self,
        path: str | Path,
        *,
        interval: int = 1,
        overwrite: bool = False,
    ) -> None:
        if interval < 1:
            raise ValueError("snapshot interval must be positive")
        self.path = Path(path).resolve()
        self.interval = interval
        self.overwrite = overwrite

    def create_logger(self) -> Any:
        from pysr.julia_import import jl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            if not self.overwrite:
                raise FileExistsError(self.path)
            self.path.unlink()
        jl.seval(LOGGER_JULIA_SOURCE)
        constructor = jl.seval("RefineGatePopulationLogger")
        return constructor(str(self.path), self.interval)

    def write_hparams(self, logger: Any, hparams: dict[str, Any]) -> None:
        del logger, hparams

    def close(self, logger: Any) -> None:
        del logger


def read_population_snapshots(path: str | Path) -> tuple[PopulationSnapshot, ...]:
    source = Path(path)
    snapshots: list[PopulationSnapshot] = []
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, Mapping):
                    raise ValueError("snapshot must be a JSON object")
                snapshots.append(PopulationSnapshot.from_mapping(raw))
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                raise ValueError(f"{source}:{line_number}: {error}") from error
    if not snapshots:
        raise ValueError("population snapshot file is empty")
    return tuple(snapshots)