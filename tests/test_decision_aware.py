from __future__ import annotations

from refinegate.decision_aware import (
    DecisionAwareSelector,
    ProxyEstimate,
    RefinedScore,
    SelectionEvent,
)


def estimate(key: str, point: float, radius: float) -> ProxyEstimate:
    return ProxyEstimate(
        candidate_key=key,
        point=point,
        lower=point - radius,
        upper=point + radius,
    )


def test_clear_decision_is_certified_without_refinement() -> None:
    selector = DecisionAwareSelector()
    event = SelectionEvent("event-1", ("a", "b", "c"), keep_count=1)
    estimates = {
        "a": estimate("a", 0.1, 0.01),
        "b": estimate("b", 0.3, 0.01),
        "c": estimate("c", 0.5, 0.01),
    }

    result = selector.select(
        event,
        estimates,
        lambda key: RefinedScore(key, 99.0),
        max_new_refinements=3,
    )

    assert result.selected_candidate_keys == ("a",)
    assert result.refined_candidate_keys == ()
    assert result.certified


def test_repeated_candidate_is_refined_once_across_native_events() -> None:
    selector = DecisionAwareSelector()
    calls: list[str] = []

    def refine(key: str) -> RefinedScore:
        calls.append(key)
        scores = {"shared": 0.35, "first": 0.2, "second": 0.4}
        return RefinedScore(key, scores[key], cost_seconds=0.25)

    first = selector.select(
        SelectionEvent("event-1", ("shared", "first"), keep_count=1),
        {
            "shared": estimate("shared", 0.1, 0.3),
            "first": estimate("first", 0.2, 0.05),
        },
        refine,
        max_new_refinements=1,
    )
    second = selector.select(
        SelectionEvent("event-2", ("shared", "second"), keep_count=1),
        {
            "shared": estimate("shared", 0.1, 0.3),
            "second": estimate("second", 0.4, 0.01),
        },
        refine,
        max_new_refinements=1,
    )

    assert first.refined_candidate_keys == ("shared",)
    assert second.refined_candidate_keys == ()
    assert second.cache_hit_candidate_keys == ("shared",)
    assert calls == ["shared"]
    assert len(selector.cache) == 1


def test_ambiguous_boundary_refines_candidate_that_can_flip_decision() -> None:
    selector = DecisionAwareSelector()
    event = SelectionEvent("event-1", ("a", "b", "c"), keep_count=1)
    estimates = {
        "a": estimate("a", 0.10, 0.20),
        "b": estimate("b", 0.11, 0.02),
        "c": estimate("c", 0.80, 0.01),
    }

    result = selector.select(
        event,
        estimates,
        lambda key: RefinedScore(key, 0.40, cost_seconds=0.1),
        max_new_refinements=1,
    )

    assert result.refined_candidate_keys == ("a",)
    assert result.selected_candidate_keys == ("b",)
    assert result.certified
    assert result.new_refinement_cost_seconds == 0.1


def test_refinement_budget_is_hard() -> None:
    selector = DecisionAwareSelector()
    event = SelectionEvent("event-1", ("a", "b"), keep_count=1)
    estimates = {
        "a": estimate("a", 0.10, 0.20),
        "b": estimate("b", 0.11, 0.20),
    }

    result = selector.select(
        event,
        estimates,
        lambda key: RefinedScore(key, 0.50),
        max_new_refinements=0,
    )

    assert result.refined_candidate_keys == ()
    assert not result.certified