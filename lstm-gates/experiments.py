"""Numbers for /blog/lstm-gates.
python experiments.py recall <default|bias1|bias3> <distance> <seed>  |  python experiments.py text <default|bias1>  |  python experiments.py"""
import json, sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from lstm_step import set_forget_bias

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "first-thai-lstm"))
RUNS = HERE.parent / "data_cache" / "rnn-lstm" / "runs-gates"; RUNS.mkdir(exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")
torch.set_flush_denormal(True)
DISTANCES, SYMBOLS, SEEDS = (20, 40, 80), 8, 10
BIAS = {"default": None, "bias1": 1.0, "bias3": 3.0}


class Recall(nn.Module):
    def __init__(self, bias, size=64):
        super().__init__()
        self.rnn = nn.LSTM(2 * SYMBOLS, size, batch_first=True); self.out = nn.Linear(size, SYMBOLS)
        if bias is not None:
            set_forget_bias(self.rnn, bias)

    def forward(self, x):
        return self.out(self.rnn(nn.functional.one_hot(x, 2 * SYMBOLS).float())[0][:, -1])


def batch(n, distance):
    """Same task as ../vanishing-gradient-rnn: recall the first token after `distance` distractors."""
    y = torch.randint(SYMBOLS, (n,))
    return torch.cat([y[:, None], torch.randint(SYMBOLS, 2 * SYMBOLS, (n, distance))], 1), y


def recall(variant, distance, seed, steps=2000):
    torch.set_num_threads(1); torch.manual_seed(seed)
    model = Recall(BIAS[variant]); opt = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(steps):
        x, y = batch(64, distance)
        opt.zero_grad(); nn.functional.cross_entropy(model(x), y).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    x, y = batch(2000, distance)
    with torch.no_grad():
        acc = (model(x).argmax(1) == y).float().mean().item()
    (RUNS / f"{variant}-{distance}-{seed}.json").write_text(json.dumps(acc))


def text(variant):
    """Same measurement as ../vanishing-gradient-rnn, with the LSTM of ../first-thai-lstm (characters)."""
    from sentiment import LSTMClassifier, Batches, load
    torch.set_num_threads(3); torch.manual_seed(0)
    train, _, test = load(HERE.parent / "data_cache" / "rnn-lstm" / "wisesight"); data = Batches(train)
    model = LSTMClassifier(len(data.ids) + 2)
    if BIAS[variant] is not None:
        set_forget_bias(model.lstm, BIAS[variant])
    rows = [r for r in data.encode(test) if len(r[0]) >= 101]

    def profile():
        g = []
        for x, n, y in data.make(rows, size=128):
            e = model.embed(x).detach().requires_grad_()
            last = model.lstm(e)[0][torch.arange(len(x)), n - 1]
            nn.functional.cross_entropy(model.out(last), y, reduction="sum").backward()
            s = e.grad.norm(dim=2)
            g.append(torch.stack([s[torch.arange(len(x)), n - 1 - k] for k in range(101)], 1))
        r = torch.cat(g); return (r / r[:, :1]).median(0).values.tolist()
    out = {"texts": len(rows), "before": profile()}; opt = torch.optim.Adam(model.parameters(), 2e-3)
    enc = data.encode(train)
    for _ in range(2):
        for x, n, y in data.make(enc, shuffle=True):
            opt.zero_grad(); nn.functional.cross_entropy(model(x, n), y).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    out["after"] = profile(); (RUNS / f"text-{variant}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        text(sys.argv[2]) if sys.argv[1] == "text" else recall(sys.argv[2], int(sys.argv[3]), int(sys.argv[4])); sys.exit()
    lines = [f"recall the first of {SYMBOLS} symbols after k distractors, LSTM 64 units: seeds 0-{SEEDS - 1}, 2000 updates; solved = accuracy above 0.99 (chance {1 / SYMBOLS})"]
    for v in BIAS:
        for d in DISTANCES:
            a = np.array([json.loads((RUNS / f"{v}-{d}-{s}.json").read_text()) for s in range(SEEDS)])
            lines.append(f"  {v:8} k={d:3} solved {int((a > 0.99).sum()):2}/{SEEDS} | accuracy {a.round(2).tolist()}")
    for v in ("default", "bias1"):
        t = json.loads((RUNS / f"text-{v}.json").read_text())
        for w in ("before", "after"):
            lines.append(f"  Thai text gradient, {v}, {w} training ({t['texts']} texts): " + str({k: float(f'{t[w][k]:.2g}') for k in (1, 5, 10, 20, 50, 100)}))
    print("\n".join(lines)); (HERE / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
