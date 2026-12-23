"""Compare two recurrent layers fairly: match the parameters, then compare several seeds, not one."""
import numpy as np
from scipy import stats
from torch import nn


def parameters(layer):
    return sum(p.numel() for p in layer.parameters())


def matching_gru(lstm):
    """The GRU hidden size whose parameter count is closest to the given one-layer LSTM."""
    sizes = range(lstm.hidden_size, 2 * lstm.hidden_size)
    return min(sizes, key=lambda h: abs(parameters(nn.GRU(lstm.input_size, h)) - parameters(lstm)))


def compare(a, b, level=0.95):
    """Scores of a and b over seeds: mean difference b - a, its Welch interval, and how often one run of b wins."""
    a, b = np.asarray(a), np.asarray(b)
    interval = stats.ttest_ind(b, a, equal_var=False).confidence_interval(level)
    wins = (b[:, None] > a[None, :]).mean()
    return b.mean() - a.mean(), interval.low, interval.high, wins


if __name__ == "__main__":
    lstm = nn.LSTM(64, 128)
    size = matching_gru(lstm)
    print(f"LSTM 128: {parameters(lstm):,} parameters")
    print(f"GRU  128: {parameters(nn.GRU(64, 128)):,} parameters")
    print(f"GRU  {size}: {parameters(nn.GRU(64, size)):,} parameters")
