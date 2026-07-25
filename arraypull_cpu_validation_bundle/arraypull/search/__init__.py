"""Search-native scoring and ranking utilities."""

from .live_search import (
    BreedingConfig,
    CandidateGenome,
    PostfixToken,
    SearchGrammar,
    SearchLimits,
    VariationKind,
    breed_next_generation,
    mark_target_equivalence,
    point_mutation,
    postfix_depth,
    random_initial_population,
    subtree_crossover,
    subtree_mutation,
    validate_postfix,
)
from .lookahead import (
    LookaheadResult,
    adam_lookahead,
    gauss_newton_lookahead,
    raw_scores,
)
from .ranking import RankingMetrics, ranking_metrics
from .recovery import (
    RecoveryAuditResult,
    RecoveryEvaluationError,
    SymbolicEquivalenceResult,
    parameterized_symbolic_equivalence,
    verify_exact_recovery,
)

__all__ = [
    "BreedingConfig",
    "CandidateGenome",
    "LookaheadResult",
    "PostfixToken",
    "RankingMetrics",
    "RecoveryAuditResult",
    "RecoveryEvaluationError",
    "SearchGrammar",
    "SearchLimits",
    "SymbolicEquivalenceResult",
    "VariationKind",
    "adam_lookahead",
    "breed_next_generation",
    "gauss_newton_lookahead",
    "mark_target_equivalence",
    "parameterized_symbolic_equivalence",
    "point_mutation",
    "postfix_depth",
    "ranking_metrics",
    "random_initial_population",
    "raw_scores",
    "subtree_crossover",
    "subtree_mutation",
    "validate_postfix",
    "verify_exact_recovery",
]
