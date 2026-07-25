"""Ranking-fidelity metrics for approximate symbolic-program scores."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
from scipy import stats


@dataclasses.dataclass(frozen=True)
class RankingMetrics:
    kendall_tau: float
    spearman_rho: float
    top_fraction: float
    top_recall: float
    false_discard_rate: float
    ndcg: float
    reference_valid: int
    approximate_valid: int
    target_best_rank: int | None


def _finite_rank(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    if not np.any(finite):
        return np.full(values.shape, float(values.size), dtype=np.float64)
    maximum = float(np.max(values[finite]))
    replacement = maximum + max(1.0, abs(maximum))
    safe = np.where(finite, values, replacement)
    return stats.rankdata(safe, method="average")


def _ndcg(reference_rank: np.ndarray, approximate_order: np.ndarray) -> float:
    relevance = 1.0 / np.log2(reference_rank + 1.0)
    observed = relevance[approximate_order]
    ideal = np.sort(relevance)[::-1]
    discount = 1.0 / np.log2(np.arange(2, reference_rank.size + 2))
    denominator = float(np.sum(ideal * discount))
    return float(np.sum(observed * discount) / denominator) if denominator else math.nan


def ranking_metrics(
    approximate_scores,
    reference_scores,
    *,
    top_fraction: float = 0.10,
    target_mask=None,
) -> RankingMetrics:
    approximate = np.asarray(approximate_scores, dtype=np.float64)
    reference = np.asarray(reference_scores, dtype=np.float64)
    if approximate.ndim != 1 or reference.shape != approximate.shape:
        raise ValueError("approximate and reference scores must be same-shaped vectors")
    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must lie in (0, 1]")
    count = approximate.size
    keep = max(1, int(math.ceil(count * top_fraction)))
    approximate_rank = _finite_rank(approximate)
    reference_rank = _finite_rank(reference)
    reference_valid_mask = np.isfinite(reference)
    reference_top = np.argsort(reference_rank, kind="stable")[:keep]
    approximate_top = np.argsort(approximate_rank, kind="stable")[:keep]
    intersection = np.intersect1d(reference_top, approximate_top, assume_unique=False)
    recall = float(intersection.size / keep)
    if int(np.sum(reference_valid_mask)) >= 2:
        valid_approximate_rank = _finite_rank(approximate[reference_valid_mask])
        valid_reference_rank = _finite_rank(reference[reference_valid_mask])
        kendall_value = float(stats.kendalltau(
            valid_approximate_rank,
            valid_reference_rank,
            nan_policy="omit",
        ).statistic)
        spearman_value = float(stats.spearmanr(
            valid_approximate_rank,
            valid_reference_rank,
            nan_policy="omit",
        ).statistic)
    else:
        kendall_value = math.nan
        spearman_value = math.nan
    target_best_rank: int | None = None
    if target_mask is not None:
        mask = np.asarray(target_mask, dtype=bool)
        if mask.shape != approximate.shape:
            raise ValueError("target_mask must match the score vectors")
        if np.any(mask):
            target_best_rank = int(np.min(approximate_rank[mask]))
    return RankingMetrics(
        kendall_tau=kendall_value,
        spearman_rho=spearman_value,
        top_fraction=float(top_fraction),
        top_recall=recall,
        false_discard_rate=1.0 - recall,
        ndcg=_ndcg(reference_rank, np.argsort(approximate_rank, kind="stable")),
        reference_valid=int(np.sum(np.isfinite(reference))),
        approximate_valid=int(np.sum(np.isfinite(approximate))),
        target_best_rank=target_best_rank,
    )
