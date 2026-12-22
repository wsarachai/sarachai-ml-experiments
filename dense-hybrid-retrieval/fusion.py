"""Two ways to combine ranked lists from different retrievers."""
from collections import defaultdict


def rrf(lists, k=60, top=10):
    """Reciprocal rank fusion. lists: document numbers, best first, one list per retriever."""
    scores = defaultdict(float)
    for ranked in lists:
        for rank, document in enumerate(ranked, 1):
            scores[document] += 1 / (k + rank)
    return sorted(scores, key=lambda d: (-scores[d], d))[:top]


def weighted(dense, sparse, alpha=0.5, top=10):
    """Mix two {document: score} dicts after scaling each to 0-1. alpha is the weight of dense."""
    def scale(scores):
        low, high = min(scores.values()), max(scores.values())
        return {d: (s - low) / ((high - low) or 1) for d, s in scores.items()}
    a, b = scale(dense) if dense else {}, scale(sparse) if sparse else {}
    mixed = {d: alpha * a.get(d, 0) + (1 - alpha) * b.get(d, 0) for d in a.keys() | b.keys()}
    return sorted(mixed, key=lambda d: (-mixed[d], d))[:top]
