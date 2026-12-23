"""One LSTM step written out, checked against torch.nn.LSTM."""
import torch
from torch import nn


def lstm_step(x, h, c, lstm):
    """PyTorch stores the weights of the four parts stacked in the order i, f, g, o."""
    a = lstm.weight_ih_l0 @ x + lstm.bias_ih_l0 + lstm.weight_hh_l0 @ h + lstm.bias_hh_l0
    i, f, g, o = a.chunk(4)
    i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)   # gates: between 0 and 1
    c = f * c + i * torch.tanh(g)                                    # keep part of the old, add part of the new
    return o * torch.tanh(c), c, f


def set_forget_bias(lstm, value):
    """PyTorch adds two bias vectors, so put the value in one and zero in the other."""
    n = lstm.hidden_size
    with torch.no_grad():
        lstm.bias_ih_l0[n:2 * n] = value
        lstm.bias_hh_l0[n:2 * n] = 0


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(50, 16)
    for bias in (None, 1.0, 3.0):
        lstm = nn.LSTM(16, 64)
        if bias is not None:
            set_forget_bias(lstm, bias)
        h = c = torch.zeros(64)
        forget = []
        for t in range(len(x)):
            h, c, f = lstm_step(x[t], h, c, lstm)
            forget.append(f)
        same = torch.allclose(h, lstm(x)[0][-1], atol=1e-6)
        f = torch.stack(forget)
        print(f"forget bias {bias or 'default'}: same as nn.LSTM {same}, "
              f"mean forget gate {f.mean():.2f}, kept after 50 steps {f.prod(0).mean():.1e}")
