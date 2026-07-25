from __future__ import annotations

import dataclasses

import pytest

from arraypull.search import (
    BreedingConfig,
    SearchGrammar,
    SearchLimits,
    breed_next_generation,
    mark_target_equivalence,
    point_mutation,
    postfix_depth,
    random_initial_population,
    subtree_crossover,
    subtree_mutation,
    validate_postfix,
)


@pytest.fixture
def grammar() -> SearchGrammar:
    return SearchGrammar(
        variables=("x0", "x1"),
        parameters=("p0", "p1"),
        constants=(-2.0, -1.0, 0.0, 0.5, 1.0, 2.0),
        unary_operators=("neg", "square", "sin", "cos"),
        binary_operators=("add", "sub", "mul", "div"),
        operator_probability=0.85,
    )


@pytest.fixture
def limits() -> SearchLimits:
    return SearchLimits(max_depth=4, max_nodes=15)


def _assert_valid_population(
    population,
    grammar: SearchGrammar,
    limits: SearchLimits,
) -> None:
    for candidate in population:
        assert validate_postfix(candidate.tokens, grammar, limits) == candidate.tokens
        assert candidate.node_count <= limits.max_nodes
        assert postfix_depth(candidate.tokens, grammar) <= limits.max_depth
        ir = candidate.to_ir(grammar)
        assert ir.node_count == candidate.node_count


def test_initial_population_is_immutable_deterministic_and_target_agnostic(
    grammar: SearchGrammar,
    limits: SearchLimits,
) -> None:
    first = random_initial_population(
        grammar,
        limits,
        population_size=32,
        seed=714,
    )
    replay = random_initial_population(
        grammar,
        limits,
        population_size=32,
        seed=714,
    )
    other_seed = random_initial_population(
        grammar,
        limits,
        population_size=32,
        seed=715,
    )

    assert first == replay
    assert [candidate.candidate_id for candidate in first] != [
        candidate.candidate_id for candidate in other_seed
    ]
    assert len({candidate.candidate_id for candidate in first}) == len(first)
    assert all(candidate.generation == 0 for candidate in first)
    assert all(candidate.parent_ids == () for candidate in first)
    assert not any(candidate.target_lineage for candidate in first)
    _assert_valid_population(first, grammar, limits)

    with pytest.raises(dataclasses.FrozenInstanceError):
        first[0].generation = 9


def test_postfix_variation_operators_preserve_validity_and_bounds(
    grammar: SearchGrammar,
    limits: SearchLimits,
) -> None:
    lhs = ("p0", "x0", "mul", "p1", "add")
    rhs = ("x1", "square", 0.5, "p0", "mul", "sub")

    subtree_results = {
        subtree_mutation(lhs, grammar, limits, seed=seed)
        for seed in range(24)
    }
    point_results = {
        point_mutation(lhs, grammar, limits, seed=seed)
        for seed in range(24)
    }
    crossover_results = {
        subtree_crossover(lhs, rhs, grammar, limits, seed=seed)
        for seed in range(24)
    }

    assert any(tokens != lhs for tokens in subtree_results)
    assert any(tokens != lhs for tokens in point_results)
    assert any(tokens != lhs for tokens in crossover_results)
    assert all(len(tokens) == len(lhs) for tokens in point_results)
    assert all(
        postfix_depth(tokens, grammar) == postfix_depth(lhs, grammar)
        for tokens in point_results
    )
    for tokens in subtree_results | point_results | crossover_results:
        assert validate_postfix(tokens, grammar, limits) == tokens


def test_breeding_has_elites_variation_immigrants_and_stable_provenance(
    grammar: SearchGrammar,
    limits: SearchLimits,
) -> None:
    current = random_initial_population(
        grammar,
        limits,
        population_size=16,
        seed=1001,
    )
    selected = (7, 2, 11, 4)
    config = BreedingConfig(
        population_size=11,
        elite_count=2,
        immigrant_count=2,
        variation_schedule=(
            "subtree_mutation",
            "point_mutation",
            "crossover",
        ),
    )

    children = breed_next_generation(
        current,
        selected,
        grammar,
        limits,
        config,
        seed=2002,
    )
    replay = breed_next_generation(
        current,
        selected,
        grammar,
        limits,
        config,
        seed=2002,
    )

    assert children == replay
    assert len(children) == config.population_size
    assert len({candidate.candidate_id for candidate in children}) == len(children)
    assert all(candidate.generation == 1 for candidate in children)
    _assert_valid_population(children, grammar, limits)

    assert children[0].tokens == current[selected[0]].tokens
    assert children[0].parent_ids == (current[selected[0]].candidate_id,)
    assert children[1].tokens == current[selected[1]].tokens
    assert children[1].parent_ids == (current[selected[1]].candidate_id,)

    selected_ids = {current[index].candidate_id for index in selected}
    variation = children[
        config.elite_count : config.population_size - config.immigrant_count
    ]
    assert all(set(candidate.parent_ids) <= selected_ids for candidate in variation)
    assert all(candidate.parent_ids for candidate in variation)
    assert len(variation[0].parent_ids) == 1
    assert len(variation[1].parent_ids) == 1
    assert len(variation[2].parent_ids) == 2

    immigrants = children[-config.immigrant_count :]
    assert all(candidate.parent_ids == () for candidate in immigrants)
    assert not any(candidate.target_lineage for candidate in immigrants)


def test_caller_marked_target_lineage_propagates_but_not_to_immigrants(
    grammar: SearchGrammar,
    limits: SearchLimits,
) -> None:
    current = random_initial_population(
        grammar,
        limits,
        population_size=8,
        seed=80,
    )
    original_id = current[3].candidate_id
    marked = mark_target_equivalence(current, [3])
    assert marked[3].candidate_id == original_id
    assert marked[3].target_lineage
    assert not current[3].target_lineage

    config = BreedingConfig(
        population_size=7,
        elite_count=1,
        immigrant_count=1,
    )
    children = breed_next_generation(
        current,
        [3],
        grammar,
        limits,
        config,
        seed=81,
        target_equivalent_indices=[3],
    )

    assert all(candidate.target_lineage for candidate in children[:-1])
    assert not children[-1].target_lineage
    assert children[-1].parent_ids == ()
    assert all(
        candidate.parent_ids == (original_id,) for candidate in children[:-1]
    )

    grandchildren = breed_next_generation(
        children,
        [0],
        grammar,
        limits,
        BreedingConfig(
            population_size=3,
            elite_count=1,
            immigrant_count=0,
        ),
        seed=82,
    )
    assert all(candidate.target_lineage for candidate in grandchildren)


def test_tight_limits_and_invalid_selection_are_enforced(
    grammar: SearchGrammar,
) -> None:
    leaf_limits = SearchLimits(max_depth=0, max_nodes=1)
    current = random_initial_population(
        grammar,
        leaf_limits,
        population_size=5,
        seed=5,
    )
    children = breed_next_generation(
        current,
        [0, 1],
        grammar,
        leaf_limits,
        BreedingConfig(
            population_size=5,
            elite_count=1,
            immigrant_count=1,
        ),
        seed=6,
    )
    assert all(candidate.node_count == 1 for candidate in children)
    assert all(postfix_depth(candidate.tokens, grammar) == 0 for candidate in children)

    with pytest.raises(IndexError):
        breed_next_generation(
            current,
            [99],
            grammar,
            leaf_limits,
            BreedingConfig(
                population_size=2,
                elite_count=1,
                immigrant_count=0,
            ),
            seed=7,
        )
    with pytest.raises(ValueError, match="duplicates"):
        breed_next_generation(
            current,
            [0, 0],
            grammar,
            leaf_limits,
            BreedingConfig(
                population_size=2,
                elite_count=1,
                immigrant_count=0,
            ),
            seed=7,
        )
