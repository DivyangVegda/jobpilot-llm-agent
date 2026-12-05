from __future__ import annotations

import math


def dcg(grades: list[int]) -> float:
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades))


def ndcg_at_k(ranked_grades: list[int], all_grades: list[int], k: int = 10) -> float:
    ideal = dcg(sorted(all_grades, reverse=True)[:k])
    return dcg(ranked_grades[:k]) / ideal if ideal else 0.0


def mrr(ranked_grades: list[int]) -> float:
    for i, g in enumerate(ranked_grades, 1):
        if g > 0:
            return 1.0 / i
    return 0.0


def precision_at_k(ranked_grades: list[int], k: int = 5) -> float:
    top = ranked_grades[:k]
    return sum(1 for g in top if g > 0) / k if k else 0.0


def recall_at_k(ranked_grades: list[int], total_relevant: int, k: int = 10) -> float:
    return sum(1 for g in ranked_grades[:k] if g > 0) / total_relevant if total_relevant else 0.0
