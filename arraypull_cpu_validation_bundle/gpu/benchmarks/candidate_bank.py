"""Deterministic heterogeneous candidate banks for ranking-fidelity studies."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

import arraypull as ap


UNARY = ("neg", "square", "exp", "log")
BINARY = ("add", "sub", "mul", "div")
OPERATORS = frozenset((*UNARY, *BINARY))


@dataclasses.dataclass(frozen=True)
class CandidateBank:
    equation: str
    seed: int
    batch: ap.ProgramBatch
    categories: tuple[str, ...]
    target_structure_mask: torch.Tensor
    X_train: torch.Tensor
    y_train: torch.Tensor
    X_validation: torch.Tensor
    y_validation: torch.Tensor
    true_parameters: torch.Tensor
    true_ir: ap.NativeExpressionIR

    def to(self, device: torch.device | str) -> "CandidateBank":
        return dataclasses.replace(
            self,
            batch=self.batch.to(device),
            target_structure_mask=self.target_structure_mask.to(device),
            X_train=self.X_train.to(device),
            y_train=self.y_train.to(device),
            X_validation=self.X_validation.to(device),
            y_validation=self.y_validation.to(device),
            true_parameters=self.true_parameters.to(device),
        )


def _as_dict(value: DictConfig | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(value, DictConfig):
        converted = OmegaConf.to_container(value, resolve=True)
        assert isinstance(converted, dict)
        return converted
    return dict(value)


def _random_leaf(
    rng: np.random.Generator,
    variables: Sequence[str],
    parameters: Sequence[str],
) -> str | float:
    draw = float(rng.random())
    if draw < 0.42:
        return str(rng.choice(variables))
    if draw < 0.84:
        return str(rng.choice(parameters))
    return float(rng.choice((-2.0, -1.0, -0.5, 0.5, 1.0, 2.0)))


def _random_tree(
    rng: np.random.Generator,
    variables: Sequence[str],
    parameters: Sequence[str],
    *,
    depth: int,
) -> list[str | float]:
    if depth <= 0 or rng.random() < 0.28:
        return [_random_leaf(rng, variables, parameters)]
    if rng.random() < 0.30:
        return [
            *_random_tree(rng, variables, parameters, depth=depth - 1),
            str(rng.choice(UNARY)),
        ]
    return [
        *_random_tree(rng, variables, parameters, depth=depth - 1),
        *_random_tree(rng, variables, parameters, depth=depth - 1),
        str(rng.choice(BINARY)),
    ]


def _mutate_tokens(
    tokens: Sequence[str | float],
    rng: np.random.Generator,
    variables: Sequence[str],
    parameters: Sequence[str],
    *,
    edits: int,
) -> list[str | float]:
    mutated = list(tokens)
    for _ in range(edits):
        index = int(rng.integers(0, len(mutated)))
        token = str(mutated[index]).lower()
        if token in UNARY:
            mutated[index] = str(rng.choice([item for item in UNARY if item != token]))
        elif token in BINARY:
            mutated[index] = str(rng.choice([item for item in BINARY if item != token]))
        else:
            replacement = _random_leaf(rng, variables, parameters)
            if str(replacement) == str(mutated[index]):
                replacement = str(rng.choice(parameters))
            mutated[index] = replacement
    return mutated


def _ir(
    tokens: Sequence[str | float],
    variables: Sequence[str],
    parameters: Sequence[str],
) -> ap.NativeExpressionIR:
    return ap.NativeExpressionIR.from_postfix(
        tokens,
        variables=variables,
        parameters=parameters,
    )


def _category_counts(population: int, fractions: Mapping[str, float]) -> dict[str, int]:
    names = list(fractions)
    raw = {name: population * float(fractions[name]) for name in names}
    counts = {name: int(np.floor(value)) for name, value in raw.items()}
    remaining = population - sum(counts.values())
    order = sorted(names, key=lambda name: raw[name] - counts[name], reverse=True)
    for name in order[:remaining]:
        counts[name] += 1
    if sum(counts.values()) != population:
        raise AssertionError("candidate category allocation failed")
    return counts


def _sample_inputs(
    rng: np.random.Generator,
    ranges: Sequence[Sequence[float]],
    samples: int,
) -> torch.Tensor:
    columns = [
        rng.uniform(float(bounds[0]), float(bounds[1]), size=samples)
        for bounds in ranges
    ]
    return torch.tensor(np.stack(columns, axis=1), dtype=torch.float32)


def _target_values(
    ir: ap.NativeExpressionIR,
    X: torch.Tensor,
    true_parameters: torch.Tensor,
) -> torch.Tensor:
    program = ap.compile_formula(
        ir,
        parameters=true_parameters.reshape(1, -1),
        domain_mode="strict",
    )
    values = program.evaluate(X)[0]
    if not torch.all(torch.isfinite(values)):
        raise ValueError("configured target expression is invalid on its data range")
    return values


def build_candidate_bank(
    equation_cfg: DictConfig | Mapping[str, Any],
    experiment_cfg: DictConfig | Mapping[str, Any],
    *,
    seed: int,
) -> CandidateBank:
    equation = _as_dict(equation_cfg)
    experiment = _as_dict(experiment_cfg)
    rng = np.random.default_rng(int(seed))
    variables = tuple(str(item) for item in experiment["variables"])
    parameter_slots = int(experiment["parameter_slots"])
    parameters = tuple(f"p{index}" for index in range(parameter_slots))
    true_tokens = list(equation["tokens"])
    true_ir = _ir(true_tokens, variables, parameters)
    true_parameters = torch.tensor(
        equation["true_parameters"], dtype=torch.float32
    )
    if int(true_parameters.numel()) != parameter_slots:
        raise ValueError("true_parameters must match parameter_slots")

    population = int(experiment["population"])
    max_nodes = int(experiment["max_nodes"])
    max_stack = int(experiment["max_stack"])
    counts = _category_counts(
        population,
        {str(k): float(v) for k, v in experiment["category_fractions"].items()},
    )
    competitor_tokens = [list(tokens) for tokens in equation.get("competitors", [])]
    if not competitor_tokens:
        competitor_tokens = [
            _mutate_tokens(
                true_tokens,
                rng,
                variables,
                parameters,
                edits=1,
            )
        ]

    token_rows: list[list[str | float]] = []
    categories: list[str] = []

    def append(category: str, tokens: Sequence[str | float]) -> None:
        candidate = list(tokens)
        if len(candidate) > max_nodes:
            candidate = _random_tree(
                rng,
                variables,
                parameters,
                depth=int(experiment["random_depth"]),
            )
            category = "random"
        _ir(candidate, variables, parameters)
        token_rows.append(candidate)
        categories.append(category)

    for _ in range(counts.get("correct", 0)):
        append("correct", true_tokens)
    equivalent_variants = (
        [*true_tokens, 0.0, "add"],
        [*true_tokens, 1.0, "mul"],
    )
    for index in range(counts.get("equivalent", 0)):
        append("equivalent", equivalent_variants[index % len(equivalent_variants)])
    for _ in range(counts.get("one_edit", 0)):
        append(
            "one_edit",
            _mutate_tokens(
                true_tokens, rng, variables, parameters, edits=1
            ),
        )
    for _ in range(counts.get("two_edit", 0)):
        append(
            "two_edit",
            _mutate_tokens(
                true_tokens, rng, variables, parameters, edits=2
            ),
        )
    for index in range(counts.get("competitor", 0)):
        append("competitor", competitor_tokens[index % len(competitor_tokens)])
    for _ in range(counts.get("random", 0)):
        tokens = _random_tree(
            rng,
            variables,
            parameters,
            depth=int(experiment["random_depth"]),
        )
        while len(tokens) > max_nodes:
            tokens = _random_tree(
                rng,
                variables,
                parameters,
                depth=max(1, int(experiment["random_depth"]) - 1),
            )
        append("random", tokens)
    invalid_template = ["x0", 10.0, "sub", "log"]
    for _ in range(counts.get("invalid", 0)):
        append("invalid", invalid_template)
    overparameterized = [*true_tokens, "p3", 0.0, "mul", "add"]
    for _ in range(counts.get("overparameterized", 0)):
        append("overparameterized", overparameterized)

    if len(token_rows) != population:
        raise AssertionError(
            f"built {len(token_rows)} candidates, expected {population}"
        )
    permutation = rng.permutation(population)
    token_rows = [token_rows[int(index)] for index in permutation]
    categories = [categories[int(index)] for index in permutation]
    irs = [_ir(tokens, variables, parameters) for tokens in token_rows]
    lower, upper = map(float, experiment["initial_parameter_range"])
    initial_parameters = torch.tensor(
        rng.uniform(lower, upper, size=(population, parameter_slots)),
        dtype=torch.float32,
    )
    batch = ap.ProgramBatch.from_irs(
        irs,
        initial_parameters,
        max_nodes=max_nodes,
        max_stack=max_stack,
        parameter_slots=parameter_slots,
    )

    data_seed = int(seed) ^ 0x5A17
    train_rng = np.random.default_rng(data_seed)
    validation_rng = np.random.default_rng(data_seed ^ 0x3C91)
    ranges = equation["ranges"]
    X_train = _sample_inputs(train_rng, ranges, int(experiment["train_samples"]))
    X_validation = _sample_inputs(
        validation_rng, ranges, int(experiment["validation_samples"])
    )
    y_train = _target_values(true_ir, X_train, true_parameters)
    y_validation = _target_values(true_ir, X_validation, true_parameters)
    noise = float(experiment["noise"])
    if noise:
        scale = max(float(torch.std(y_train)), 1e-6)
        generator = torch.Generator().manual_seed(data_seed ^ 0x11B3)
        y_train = y_train + noise * scale * torch.randn(
            y_train.shape,
            generator=generator,
            dtype=y_train.dtype,
        )

    target_mask = torch.tensor(
        [
            category in {"correct", "equivalent", "overparameterized"}
            for category in categories
        ],
        dtype=torch.bool,
    )
    return CandidateBank(
        equation=str(equation["name"]),
        seed=int(seed),
        batch=batch,
        categories=tuple(categories),
        target_structure_mask=target_mask,
        X_train=X_train,
        y_train=y_train,
        X_validation=X_validation,
        y_validation=y_validation,
        true_parameters=true_parameters,
        true_ir=true_ir,
    )
