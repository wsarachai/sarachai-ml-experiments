"""A small weekly monitor: compare new rows with the training rows, column by column."""
import numpy as np
import pandas as pd


def shares(col, edges):
    if edges is not None:
        col = pd.cut(col, edges)
    return col.astype(object).where(col.notna(), "missing").value_counts(normalize=True)


def distance(train, new):
    edges = None
    if pd.api.types.is_numeric_dtype(train):
        cuts = train.quantile(np.linspace(0.1, 0.9, 9))
        edges = np.unique(np.r_[-np.inf, cuts, np.inf])
    a, b = shares(train, edges), shares(new, edges)
    return a.sub(b, fill_value=0).abs().sum() / 2


def normal_limits(train, holdout, rows, rounds=200):
    """The largest distance that sampling alone produces for a window of this size."""
    limits = pd.Series(0.0, index=train.columns)
    for seed in range(rounds):
        window = holdout.sample(rows, random_state=seed)
        for c in train.columns:
            limits[c] = max(limits[c], distance(train[c], window[c]))
    return limits


def check(train, new, limits, factor=1.5):
    d = pd.Series({c: distance(train[c], new[c]) for c in train.columns})
    return d[d > factor * limits].sort_values(ascending=False)
