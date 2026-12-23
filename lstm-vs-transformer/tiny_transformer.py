"""A small Transformer encoder that classifies a sequence, sized to match a one-layer LSTM."""
import math

import torch
from torch import nn


def positions(length, size):
    """Sinusoidal position vectors (Vaswani et al., 2017): attention alone does not see the order."""
    place = torch.arange(length)[:, None]
    rate = torch.exp(torch.arange(0, size, 2) * (-math.log(10000.0) / size))
    table = torch.zeros(length, size)
    table[:, 0::2], table[:, 1::2] = torch.sin(place * rate), torch.cos(place * rate)
    return table


class TinyTransformer(nn.Module):
    def __init__(self, vocabulary, classes, size=64, heads=4, layers=2, use_positions=True):
        super().__init__()
        self.embed = nn.Embedding(vocabulary, size, padding_idx=0)
        self.use_positions = use_positions
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(size, heads, 4 * size, dropout=0.1, batch_first=True, norm_first=True)
            for _ in range(layers))
        for layer in self.layers:
            layer.self_attn.dropout = 0.0      # keep dropout on the residuals only; 2-3 times faster on a CPU
        self.out = nn.Linear(size, classes)

    def states(self, x, lengths):
        """One vector per token; every token can look at every other real token directly."""
        padding = torch.arange(x.shape[1]) >= lengths[:, None]     # True = ignore this position
        h = self.embed(x)
        if self.use_positions:
            h = h + positions(x.shape[1], h.shape[2])
        for layer in self.layers:
            h = layer(h, src_key_padding_mask=padding)
        return h, padding

    def forward(self, x, lengths):
        h, padding = self.states(x, lengths)
        h = h.masked_fill(padding[:, :, None], 0)
        return self.out(h.sum(1) / lengths[:, None])               # mean over the real tokens


if __name__ == "__main__":
    count = lambda module: sum(p.numel() for p in module.parameters())
    torch.manual_seed(0)
    model = TinyTransformer(vocabulary=100, classes=4).eval()
    print(f"LSTM 64 -> 128:         {count(nn.LSTM(64, 128)):,} parameters")
    print(f"Transformer, 2 layers:  {count(model.layers):,} parameters")

    x = torch.tensor([[5, 6, 7, 8]])
    n = torch.tensor([4])
    padded = torch.tensor([[5, 6, 7, 8, 0, 0, 0]])
    print("padding changes the output:", not torch.allclose(model(x, n), model(padded, n), atol=1e-5))
    for use in (True, False):
        model.use_positions = use
        same = torch.allclose(model(x, n), model(x.flip(1), n), atol=1e-5)
        print(f"positions {use}: reversed text gives the same output: {same}")
