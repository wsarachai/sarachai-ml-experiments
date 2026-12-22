"""Retrieval metrics and the two uncertainty tools used in the article. Ranks start at 1; 0 = not found."""
import numpy as np


def recall(ranks, k):
    ranks = np.asarray(ranks)
    return ((ranks > 0) & (ranks <= k)).astype(float)


def reciprocal_rank(ranks, k=10):
    ranks = np.asarray(ranks, dtype=float)
    return np.where((ranks > 0) & (ranks <= k), 1 / np.maximum(ranks, 1), 0.0)


def ndcg(gains, all_gains, k=10):
    """gains: relevance of the returned items in order; all_gains: relevance of every relevant item."""
    def dcg(g):
        g = np.asarray(g, dtype=float)[:k]
        return float((g / np.log2(np.arange(2, len(g) + 2))).sum())
    return dcg(gains) / dcg(sorted(all_gains, reverse=True))


def bootstrap_interval(scores, rounds=10_000, seed=0):
    """95% interval of the mean, resampling questions."""
    scores = np.asarray(scores, dtype=float)
    rows = np.random.default_rng(seed).integers(0, len(scores), (rounds, len(scores)))
    return np.percentile(scores[rows].mean(axis=1), [2.5, 97.5])


def paired_test(a, b, rounds=10_000, seed=0):
    """Mean difference b - a and the two-sided p-value of a paired randomization test."""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    signs = np.random.default_rng(seed).choice([-1, 1], (rounds, len(d)))
    extreme = np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12
    return d.mean(), (extreme.sum() + 1) / (rounds + 1)
