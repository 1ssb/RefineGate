"""Target-agnostic structural variation for controlled live-search studies.

This module owns only symbolic genomes and their provenance.  Scoring,
selection, target equivalence, and stopping decisions remain the caller's
responsibility so that every experimental arm can share exactly the same
candidate-generation process.

Expression depth is measured in operator edges: a leaf has depth zero.  All
public variation functions return valid postfix programs within the supplied
``SearchLimits`` or, when no admissible change exists, the unchanged valid
program.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import numbers
import random
from collections.abc import Iterable, Sequence
from typing import Literal

from arraypull.expression.native_ir import (
    BINARY_OPS,
    UNARY_OPS,
    NativeExpressionIR,
)


PostfixToken = str | float
VariationKind = Literal[
    "subtree_mutation",
    "point_mutation",
    "crossover",
]

_SUPPORTED_UNARY = frozenset(opcode.value for opcode in UNARY_OPS)
_SUPPORTED_BINARY = frozenset(opcode.value for opcode in BINARY_OPS)
_VARIATION_KINDS = frozenset(
    {"subtree_mutation", "point_mutation", "crossover"}
)


def _ordered_unique(values: Iterable[str], *, name: str) -> tuple[str, ...]:
    result = tuple(str(value) for value in values)
    if any(not value for value in result):
        raise ValueError(f"{name} cannot contain an empty name")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} cannot contain duplicates")
    return result


@dataclasses.dataclass(frozen=True, slots=True)
class SearchGrammar:
    """The complete leaf and operator vocabulary available to a search.

    ``variables`` and ``parameters`` are kept distinct because downstream
    compilation assigns them different semantics.  Constants are normalized to
    finite floats.  Operator probabilities affect only random tree generation;
    point mutation and crossover do not change node arity.
    """

    variables: tuple[str, ...]
    parameters: tuple[str, ...] = ()
    constants: tuple[float, ...] = (-1.0, -0.5, 0.5, 1.0)
    unary_operators: tuple[str, ...] = (
        "neg",
        "square",
        "exp",
        "log",
        "sin",
        "cos",
    )
    binary_operators: tuple[str, ...] = ("add", "sub", "mul", "div")
    operator_probability: float = 0.70
    unary_probability: float = 0.35

    def __post_init__(self) -> None:
        variables = _ordered_unique(self.variables, name="variables")
        parameters = _ordered_unique(self.parameters, name="parameters")
        if set(variables) & set(parameters):
            raise ValueError("variable and parameter names must be disjoint")

        unary = tuple(str(operator).lower() for operator in self.unary_operators)
        binary = tuple(str(operator).lower() for operator in self.binary_operators)
        if len(set(unary)) != len(unary) or len(set(binary)) != len(binary):
            raise ValueError("operator lists cannot contain duplicates")
        unsupported_unary = set(unary) - _SUPPORTED_UNARY
        unsupported_binary = set(binary) - _SUPPORTED_BINARY
        if unsupported_unary:
            raise ValueError(
                f"unsupported unary operators: {sorted(unsupported_unary)}"
            )
        if unsupported_binary:
            raise ValueError(
                f"unsupported binary operators: {sorted(unsupported_binary)}"
            )

        reserved = _SUPPORTED_UNARY | _SUPPORTED_BINARY
        for leaf_name in (*variables, *parameters):
            if leaf_name.lower() in reserved:
                raise ValueError(
                    f"leaf name {leaf_name!r} conflicts with an operator"
                )
            try:
                float(leaf_name)
            except ValueError:
                pass
            else:
                raise ValueError(
                    f"leaf name {leaf_name!r} cannot look like a number"
                )

        constants = tuple(float(value) for value in self.constants)
        if any(not math.isfinite(value) for value in constants):
            raise ValueError("constants must be finite")
        constants = tuple(0.0 if value == 0.0 else value for value in constants)
        if len(set(constants)) != len(constants):
            raise ValueError("constants cannot contain duplicates")
        if not variables and not parameters and not constants:
            raise ValueError("a grammar must provide at least one leaf")

        operator_probability = float(self.operator_probability)
        unary_probability = float(self.unary_probability)
        if not 0.0 <= operator_probability <= 1.0:
            raise ValueError("operator_probability must be in [0, 1]")
        if not 0.0 <= unary_probability <= 1.0:
            raise ValueError("unary_probability must be in [0, 1]")

        object.__setattr__(self, "variables", variables)
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "constants", constants)
        object.__setattr__(self, "unary_operators", unary)
        object.__setattr__(self, "binary_operators", binary)
        object.__setattr__(self, "operator_probability", operator_probability)
        object.__setattr__(self, "unary_probability", unary_probability)

    @property
    def leaf_tokens(self) -> tuple[PostfixToken, ...]:
        """Return the configured leaf vocabulary in deterministic order."""

        return (*self.variables, *self.parameters, *self.constants)

    def to_ir(self, tokens: Sequence[str | float | int]) -> NativeExpressionIR:
        """Compile a valid genome with the repository's canonical postfix IR."""

        normalized = validate_postfix(tokens, self)
        return NativeExpressionIR.from_postfix(
            normalized,
            variables=self.variables,
            parameters=self.parameters,
        )


@dataclasses.dataclass(frozen=True, slots=True)
class SearchLimits:
    """Hard structural bounds applied to every generated program."""

    max_depth: int
    max_nodes: int

    def __post_init__(self) -> None:
        if int(self.max_depth) < 0:
            raise ValueError("max_depth must be nonnegative")
        if int(self.max_nodes) < 1:
            raise ValueError("max_nodes must be positive")
        object.__setattr__(self, "max_depth", int(self.max_depth))
        object.__setattr__(self, "max_nodes", int(self.max_nodes))


@dataclasses.dataclass(frozen=True, slots=True)
class BreedingConfig:
    """Population composition for :func:`breed_next_generation`.

    Selected parents must be supplied best-first.  Exact elite copies are
    emitted first, variation children follow the cyclic
    ``variation_schedule``, and target-agnostic random immigrants are emitted
    last.
    """

    population_size: int
    elite_count: int = 1
    immigrant_count: int = 1
    variation_schedule: tuple[VariationKind, ...] = (
        "subtree_mutation",
        "point_mutation",
        "crossover",
    )
    max_variation_attempts: int = 64

    def __post_init__(self) -> None:
        population_size = int(self.population_size)
        elite_count = int(self.elite_count)
        immigrant_count = int(self.immigrant_count)
        max_attempts = int(self.max_variation_attempts)
        schedule = tuple(str(kind) for kind in self.variation_schedule)
        if population_size <= 0:
            raise ValueError("population_size must be positive")
        if elite_count < 0 or immigrant_count < 0:
            raise ValueError("elite_count and immigrant_count must be nonnegative")
        if elite_count + immigrant_count > population_size:
            raise ValueError(
                "elite_count plus immigrant_count exceeds population_size"
            )
        variation_count = population_size - elite_count - immigrant_count
        if variation_count and not schedule:
            raise ValueError("a nonempty variation_schedule is required")
        invalid = set(schedule) - _VARIATION_KINDS
        if invalid:
            raise ValueError(f"unknown variation kinds: {sorted(invalid)}")
        if max_attempts <= 0:
            raise ValueError("max_variation_attempts must be positive")

        object.__setattr__(self, "population_size", population_size)
        object.__setattr__(self, "elite_count", elite_count)
        object.__setattr__(self, "immigrant_count", immigrant_count)
        object.__setattr__(self, "variation_schedule", schedule)
        object.__setattr__(self, "max_variation_attempts", max_attempts)


@dataclasses.dataclass(frozen=True, slots=True)
class CandidateGenome:
    """An immutable postfix genome and its generational provenance.

    ``target_lineage`` is merely caller-supplied metadata.  This module never
    receives or inspects a target expression.  Marking a candidate equivalent
    preserves its identity, while newly bred descendants receive deterministic
    new identities and inherit the lineage bit from their parents.
    """

    tokens: tuple[PostfixToken, ...]
    candidate_id: str
    parent_ids: tuple[str, ...]
    generation: int
    target_lineage: bool = False

    def __post_init__(self) -> None:
        tokens = tuple(_normalize_untyped_token(token) for token in self.tokens)
        parent_ids = tuple(str(parent_id) for parent_id in self.parent_ids)
        candidate_id = str(self.candidate_id)
        generation = int(self.generation)
        if not tokens:
            raise ValueError("candidate tokens cannot be empty")
        if not candidate_id:
            raise ValueError("candidate_id cannot be empty")
        if any(not parent_id for parent_id in parent_ids):
            raise ValueError("parent_ids cannot contain an empty ID")
        if len(set(parent_ids)) != len(parent_ids):
            raise ValueError("parent_ids cannot contain duplicates")
        if generation < 0:
            raise ValueError("generation must be nonnegative")
        object.__setattr__(self, "tokens", tokens)
        object.__setattr__(self, "candidate_id", candidate_id)
        object.__setattr__(self, "parent_ids", parent_ids)
        object.__setattr__(self, "generation", generation)
        object.__setattr__(self, "target_lineage", bool(self.target_lineage))

    @property
    def node_count(self) -> int:
        return len(self.tokens)

    def mark_target_equivalent(self) -> "CandidateGenome":
        """Return this same candidate identity marked as target-equivalent."""

        if self.target_lineage:
            return self
        return dataclasses.replace(self, target_lineage=True)

    def to_ir(self, grammar: SearchGrammar) -> NativeExpressionIR:
        """Compile this genome with the canonical native expression IR."""

        return grammar.to_ir(self.tokens)


@dataclasses.dataclass(frozen=True, slots=True)
class _Tree:
    token: PostfixToken
    children: tuple["_Tree", ...] = ()


def _normalize_untyped_token(token: str | float | int) -> PostfixToken:
    if isinstance(token, bool):
        raise TypeError("boolean values are not postfix tokens")
    if isinstance(token, numbers.Real):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("numeric postfix tokens must be finite")
        return 0.0 if value == 0.0 else value
    if isinstance(token, str) and token:
        return token
    raise TypeError(f"unsupported postfix token {token!r}")


def _leaf_token(
    token: str | float | int,
    grammar: SearchGrammar,
) -> PostfixToken:
    normalized = _normalize_untyped_token(token)
    if isinstance(normalized, str):
        if normalized in grammar.variables or normalized in grammar.parameters:
            return normalized
        try:
            numeric = float(normalized)
        except ValueError as exc:
            raise ValueError(f"unknown postfix token {normalized!r}") from exc
        normalized = 0.0 if numeric == 0.0 else numeric
    if normalized not in grammar.constants:
        raise ValueError(
            f"constant {normalized!r} is not present in the search grammar"
        )
    return normalized


def _parse_postfix(
    tokens: Sequence[str | float | int],
    grammar: SearchGrammar,
) -> _Tree:
    stack: list[_Tree] = []
    for raw_token in tokens:
        normalized = _normalize_untyped_token(raw_token)
        operator = normalized.lower() if isinstance(normalized, str) else None
        if operator in grammar.unary_operators:
            if not stack:
                raise ValueError(
                    f"postfix operator {normalized!r} has no operand"
                )
            stack.append(_Tree(operator, (stack.pop(),)))
        elif operator in grammar.binary_operators:
            if len(stack) < 2:
                raise ValueError(
                    f"postfix operator {normalized!r} has fewer than two operands"
                )
            rhs = stack.pop()
            lhs = stack.pop()
            stack.append(_Tree(operator, (lhs, rhs)))
        else:
            stack.append(_Tree(_leaf_token(normalized, grammar)))
    if len(stack) != 1:
        raise ValueError(
            f"postfix expression left {len(stack)} values on the stack"
        )
    return stack[0]


def _serialize(tree: _Tree) -> tuple[PostfixToken, ...]:
    tokens: list[PostfixToken] = []

    def visit(node: _Tree) -> None:
        for child in node.children:
            visit(child)
        tokens.append(node.token)

    visit(tree)
    return tuple(tokens)


def _tree_depth(tree: _Tree) -> int:
    if not tree.children:
        return 0
    return 1 + max(_tree_depth(child) for child in tree.children)


def _tree_size(tree: _Tree) -> int:
    return 1 + sum(_tree_size(child) for child in tree.children)


def _within_limits(tree: _Tree, limits: SearchLimits) -> bool:
    return (
        _tree_depth(tree) <= limits.max_depth
        and _tree_size(tree) <= limits.max_nodes
    )


def validate_postfix(
    tokens: Sequence[str | float | int],
    grammar: SearchGrammar,
    limits: SearchLimits | None = None,
) -> tuple[PostfixToken, ...]:
    """Validate and normalize a postfix program.

    The returned tuple is suitable for constructing a :class:`CandidateGenome`.
    When ``limits`` is supplied, both its depth and node-count constraints are
    enforced.
    """

    tree = _parse_postfix(tokens, grammar)
    if limits is not None and not _within_limits(tree, limits):
        raise ValueError(
            "postfix expression exceeds max_depth or max_nodes"
        )
    return _serialize(tree)


def postfix_depth(
    tokens: Sequence[str | float | int],
    grammar: SearchGrammar,
) -> int:
    """Return operator-edge depth for a valid postfix expression."""

    return _tree_depth(_parse_postfix(tokens, grammar))


def _random_leaf(rng: random.Random, grammar: SearchGrammar) -> _Tree:
    return _Tree(rng.choice(grammar.leaf_tokens))


def _random_tree(
    rng: random.Random,
    grammar: SearchGrammar,
    *,
    max_depth: int,
    max_nodes: int,
) -> _Tree:
    if max_nodes < 1:
        raise ValueError("a random subtree needs at least one node")
    can_unary = (
        max_depth > 0
        and max_nodes >= 2
        and bool(grammar.unary_operators)
    )
    can_binary = (
        max_depth > 0
        and max_nodes >= 3
        and bool(grammar.binary_operators)
    )
    if (
        not can_unary
        and not can_binary
        or rng.random() >= grammar.operator_probability
    ):
        return _random_leaf(rng, grammar)

    if can_unary and can_binary:
        choose_unary = rng.random() < grammar.unary_probability
    else:
        choose_unary = can_unary
    if choose_unary:
        child = _random_tree(
            rng,
            grammar,
            max_depth=max_depth - 1,
            max_nodes=max_nodes - 1,
        )
        return _Tree(rng.choice(grammar.unary_operators), (child,))

    child_budget = max_nodes - 1
    left_budget = rng.randint(1, child_budget - 1)
    right_budget = child_budget - left_budget
    lhs = _random_tree(
        rng,
        grammar,
        max_depth=max_depth - 1,
        max_nodes=left_budget,
    )
    rhs = _random_tree(
        rng,
        grammar,
        max_depth=max_depth - 1,
        max_nodes=right_budget,
    )
    return _Tree(rng.choice(grammar.binary_operators), (lhs, rhs))


def _tree_paths(tree: _Tree) -> list[tuple[tuple[int, ...], _Tree]]:
    paths: list[tuple[tuple[int, ...], _Tree]] = []

    def visit(node: _Tree, path: tuple[int, ...]) -> None:
        paths.append((path, node))
        for child_index, child in enumerate(node.children):
            visit(child, (*path, child_index))

    visit(tree, ())
    return paths


def _replace_subtree(
    tree: _Tree,
    path: tuple[int, ...],
    replacement: _Tree,
) -> _Tree:
    if not path:
        return replacement
    child_index = path[0]
    children = list(tree.children)
    children[child_index] = _replace_subtree(
        children[child_index],
        path[1:],
        replacement,
    )
    return _Tree(tree.token, tuple(children))


def _mutate_subtree_tree(
    tree: _Tree,
    grammar: SearchGrammar,
    limits: SearchLimits,
    rng: random.Random,
    attempts: int,
) -> _Tree:
    paths = _tree_paths(tree)
    total_nodes = _tree_size(tree)
    for _ in range(attempts):
        path, old_subtree = rng.choice(paths)
        outside_nodes = total_nodes - _tree_size(old_subtree)
        replacement_budget = limits.max_nodes - outside_nodes
        replacement_depth = limits.max_depth - len(path)
        if replacement_budget < 1 or replacement_depth < 0:
            continue
        replacement = _random_tree(
            rng,
            grammar,
            max_depth=replacement_depth,
            max_nodes=replacement_budget,
        )
        candidate = _replace_subtree(tree, path, replacement)
        if candidate != tree and _within_limits(candidate, limits):
            return candidate
    return tree


def _point_mutation_tree(
    tree: _Tree,
    grammar: SearchGrammar,
    rng: random.Random,
) -> _Tree:
    choices: list[tuple[tuple[int, ...], tuple[PostfixToken, ...]]] = []
    for path, node in _tree_paths(tree):
        if len(node.children) == 0:
            alternatives = tuple(
                token for token in grammar.leaf_tokens if token != node.token
            )
        elif len(node.children) == 1:
            alternatives = tuple(
                operator
                for operator in grammar.unary_operators
                if operator != node.token
            )
        else:
            alternatives = tuple(
                operator
                for operator in grammar.binary_operators
                if operator != node.token
            )
        if alternatives:
            choices.append((path, alternatives))
    if not choices:
        return tree
    path, alternatives = rng.choice(choices)
    replacement_token = rng.choice(alternatives)
    old_node = dict(_tree_paths(tree))[path]
    replacement = _Tree(replacement_token, old_node.children)
    return _replace_subtree(tree, path, replacement)


def _crossover_tree(
    lhs: _Tree,
    rhs: _Tree,
    limits: SearchLimits,
    rng: random.Random,
    attempts: int,
) -> _Tree:
    lhs_paths = _tree_paths(lhs)
    rhs_paths = _tree_paths(rhs)
    for _ in range(attempts):
        lhs_path, _old = rng.choice(lhs_paths)
        _rhs_path, donor = rng.choice(rhs_paths)
        candidate = _replace_subtree(lhs, lhs_path, donor)
        if candidate != lhs and _within_limits(candidate, limits):
            return candidate
    return lhs


def subtree_mutation(
    tokens: Sequence[str | float | int],
    grammar: SearchGrammar,
    limits: SearchLimits,
    *,
    seed: int,
    max_attempts: int = 64,
) -> tuple[PostfixToken, ...]:
    """Replace one postfix subtree with a random grammar-generated subtree."""

    if int(max_attempts) <= 0:
        raise ValueError("max_attempts must be positive")
    tree = _parse_postfix(validate_postfix(tokens, grammar, limits), grammar)
    mutated = _mutate_subtree_tree(
        tree,
        grammar,
        limits,
        random.Random(int(seed)),
        int(max_attempts),
    )
    return _serialize(mutated)


def point_mutation(
    tokens: Sequence[str | float | int],
    grammar: SearchGrammar,
    limits: SearchLimits,
    *,
    seed: int,
) -> tuple[PostfixToken, ...]:
    """Replace one leaf or same-arity operator while preserving tree shape."""

    tree = _parse_postfix(validate_postfix(tokens, grammar, limits), grammar)
    mutated = _point_mutation_tree(tree, grammar, random.Random(int(seed)))
    return _serialize(mutated)


def subtree_crossover(
    lhs_tokens: Sequence[str | float | int],
    rhs_tokens: Sequence[str | float | int],
    grammar: SearchGrammar,
    limits: SearchLimits,
    *,
    seed: int,
    max_attempts: int = 64,
) -> tuple[PostfixToken, ...]:
    """Replace a subtree of the left parent with one from the right parent."""

    if int(max_attempts) <= 0:
        raise ValueError("max_attempts must be positive")
    lhs = _parse_postfix(
        validate_postfix(lhs_tokens, grammar, limits),
        grammar,
    )
    rhs = _parse_postfix(
        validate_postfix(rhs_tokens, grammar, limits),
        grammar,
    )
    child = _crossover_tree(
        lhs,
        rhs,
        limits,
        random.Random(int(seed)),
        int(max_attempts),
    )
    return _serialize(child)


def _id_token(token: PostfixToken) -> dict[str, str]:
    if isinstance(token, str):
        return {"kind": "string", "value": token}
    return {"kind": "float", "value": float(token).hex()}


def _candidate_id(
    tokens: tuple[PostfixToken, ...],
    parent_ids: tuple[str, ...],
    generation: int,
    *,
    origin: str,
    seed: int,
    ordinal: int,
) -> str:
    payload = {
        "generation": generation,
        "ordinal": ordinal,
        "origin": origin,
        "parents": parent_ids,
        "seed": int(seed),
        "tokens": [_id_token(token) for token in tokens],
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"candidate-{hashlib.sha256(encoded).hexdigest()}"


def _new_candidate(
    tree: _Tree,
    *,
    parent_ids: tuple[str, ...],
    generation: int,
    target_lineage: bool,
    origin: str,
    seed: int,
    ordinal: int,
) -> CandidateGenome:
    tokens = _serialize(tree)
    return CandidateGenome(
        tokens=tokens,
        candidate_id=_candidate_id(
            tokens,
            parent_ids,
            generation,
            origin=origin,
            seed=seed,
            ordinal=ordinal,
        ),
        parent_ids=parent_ids,
        generation=generation,
        target_lineage=target_lineage,
    )


def random_initial_population(
    grammar: SearchGrammar,
    limits: SearchLimits,
    *,
    population_size: int,
    seed: int,
) -> tuple[CandidateGenome, ...]:
    """Generate a deterministic generation-zero population from grammar alone."""

    population_size = int(population_size)
    seed = int(seed)
    if population_size <= 0:
        raise ValueError("population_size must be positive")
    rng = random.Random(seed)
    population = []
    for ordinal in range(population_size):
        tree = _random_tree(
            rng,
            grammar,
            max_depth=limits.max_depth,
            max_nodes=limits.max_nodes,
        )
        population.append(
            _new_candidate(
                tree,
                parent_ids=(),
                generation=0,
                target_lineage=False,
                origin="initial",
                seed=seed,
                ordinal=ordinal,
            )
        )
    return tuple(population)


def mark_target_equivalence(
    population: Sequence[CandidateGenome],
    equivalent_indices: Iterable[int],
) -> tuple[CandidateGenome, ...]:
    """Mark caller-identified current candidates without inspecting a target."""

    marked = {int(index) for index in equivalent_indices}
    invalid = sorted(index for index in marked if not 0 <= index < len(population))
    if invalid:
        raise IndexError(f"target-equivalent indices are out of range: {invalid}")
    return tuple(
        candidate.mark_target_equivalent()
        if index in marked
        else candidate
        for index, candidate in enumerate(population)
    )


def _validate_population(
    population: Sequence[CandidateGenome],
    grammar: SearchGrammar,
    limits: SearchLimits,
) -> int:
    if not population:
        raise ValueError("population cannot be empty")
    generations = {candidate.generation for candidate in population}
    if len(generations) != 1:
        raise ValueError("all current candidates must share one generation")
    candidate_ids = [candidate.candidate_id for candidate in population]
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("current candidate IDs must be unique")
    for candidate in population:
        validate_postfix(candidate.tokens, grammar, limits)
    return next(iter(generations))


def breed_next_generation(
    population: Sequence[CandidateGenome],
    selected_parent_indices: Sequence[int],
    grammar: SearchGrammar,
    limits: SearchLimits,
    config: BreedingConfig,
    *,
    seed: int,
    target_equivalent_indices: Iterable[int] = (),
) -> tuple[CandidateGenome, ...]:
    """Breed one deterministic generation from caller-selected parents.

    ``selected_parent_indices`` is ordered best-first and contains the only
    candidates eligible for elitism and variation.  The optional
    ``target_equivalent_indices`` marks equivalence decisions made by the
    caller for the current generation before lineage is inherited.
    """

    current_generation = _validate_population(population, grammar, limits)
    selected_indices = tuple(int(index) for index in selected_parent_indices)
    if not selected_indices:
        raise ValueError("at least one selected parent is required")
    if len(set(selected_indices)) != len(selected_indices):
        raise ValueError("selected_parent_indices cannot contain duplicates")
    invalid = [
        index for index in selected_indices if not 0 <= index < len(population)
    ]
    if invalid:
        raise IndexError(f"selected parent indices are out of range: {invalid}")
    if config.elite_count > len(selected_indices):
        raise ValueError("elite_count exceeds the number of selected parents")

    marked_population = mark_target_equivalence(
        population,
        target_equivalent_indices,
    )
    parents = tuple(marked_population[index] for index in selected_indices)
    next_generation = current_generation + 1
    seed = int(seed)
    rng = random.Random(seed)
    children: list[CandidateGenome] = []

    def append(
        tree: _Tree,
        *,
        chosen_parents: tuple[CandidateGenome, ...],
        origin: str,
    ) -> None:
        parent_ids = tuple(parent.candidate_id for parent in chosen_parents)
        children.append(
            _new_candidate(
                tree,
                parent_ids=parent_ids,
                generation=next_generation,
                target_lineage=any(
                    parent.target_lineage for parent in chosen_parents
                ),
                origin=origin,
                seed=seed,
                ordinal=len(children),
            )
        )

    for parent in parents[: config.elite_count]:
        append(
            _parse_postfix(parent.tokens, grammar),
            chosen_parents=(parent,),
            origin="elite",
        )

    variation_count = (
        config.population_size
        - config.elite_count
        - config.immigrant_count
    )
    for variation_index in range(variation_count):
        kind = config.variation_schedule[
            variation_index % len(config.variation_schedule)
        ]
        if kind == "subtree_mutation":
            parent = rng.choice(parents)
            tree = _mutate_subtree_tree(
                _parse_postfix(parent.tokens, grammar),
                grammar,
                limits,
                rng,
                config.max_variation_attempts,
            )
            append(
                tree,
                chosen_parents=(parent,),
                origin="subtree_mutation",
            )
        elif kind == "point_mutation":
            parent = rng.choice(parents)
            tree = _point_mutation_tree(
                _parse_postfix(parent.tokens, grammar),
                grammar,
                rng,
            )
            append(
                tree,
                chosen_parents=(parent,),
                origin="point_mutation",
            )
        else:
            if len(parents) >= 2:
                lhs, rhs = rng.sample(parents, 2)
                chosen_parents = (lhs, rhs)
            else:
                lhs = rhs = parents[0]
                chosen_parents = (lhs,)
            tree = _crossover_tree(
                _parse_postfix(lhs.tokens, grammar),
                _parse_postfix(rhs.tokens, grammar),
                limits,
                rng,
                config.max_variation_attempts,
            )
            append(
                tree,
                chosen_parents=chosen_parents,
                origin="crossover",
            )

    for _ in range(config.immigrant_count):
        append(
            _random_tree(
                rng,
                grammar,
                max_depth=limits.max_depth,
                max_nodes=limits.max_nodes,
            ),
            chosen_parents=(),
            origin="immigrant",
        )

    if len(children) != config.population_size:  # pragma: no cover
        raise AssertionError("breeding did not produce the configured population")
    if len({candidate.candidate_id for candidate in children}) != len(children):
        raise AssertionError("deterministic candidate IDs collided")
    return tuple(children)


__all__ = [
    "BreedingConfig",
    "CandidateGenome",
    "PostfixToken",
    "SearchGrammar",
    "SearchLimits",
    "VariationKind",
    "breed_next_generation",
    "mark_target_equivalence",
    "point_mutation",
    "postfix_depth",
    "random_initial_population",
    "subtree_crossover",
    "subtree_mutation",
    "validate_postfix",
]
