"""Numbers for /blog/vanishing-gradient-rnn.
python experiments.py recall <variant> <distance> <seed>   |   python experiments.py text   |   python experiments.py"""
import json, sys, time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "first-thai-lstm"))
RUNS = HERE.parent / "data_cache" / "rnn-lstm" / "runs-vanishing"; RUNS.mkdir(exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")
torch.set_flush_denormal(True)
DISTANCES, SYMBOLS = (5, 10, 20, 40, 80), 8


class Recall(nn.Module):
    def __init__(self, orthogonal, size=64):
        super().__init__()
        self.rnn = nn.RNN(2 * SYMBOLS, size, batch_first=True); self.out = nn.Linear(size, SYMBOLS)
        if orthogonal:
            nn.init.orthogonal_(self.rnn.weight_hh_l0)

    def forward(self, x):
        return self.out(self.rnn(nn.functional.one_hot(x, 2 * SYMBOLS).float())[0][:, -1])


def batch(n, distance):
    """The first token (0-7) is the answer; `distance` distractors (8-15) follow it."""
    y = torch.randint(SYMBOLS, (n,))
    return torch.cat([y[:, None], torch.randint(SYMBOLS, 2 * SYMBOLS, (n, distance))], 1), y


def recall(variant, distance, seed, steps=2000):
    torch.set_num_threads(1); torch.manual_seed(seed)
    model = Recall("orthogonal" in variant); opt = torch.optim.Adam(model.parameters(), 1e-3)
    over = 0
    for _ in range(steps):
        x, y = batch(64, distance)
        opt.zero_grad(); nn.functional.cross_entropy(model(x), y).backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0 if "clip" in variant else float("inf"))
        over += int(norm > 1.0)
        opt.step()
    x, y = batch(2000, distance)
    with torch.no_grad():
        acc = (model(x).argmax(1) == y).float().mean().item()
    (RUNS / f"{variant}-{distance}-{seed}.json").write_text(json.dumps([acc, over])); print(variant, distance, seed, acc, flush=True)


def text():
    """Gradient of the loss at each character of real Thai texts, for a tanh RNN before and after training."""
    from sentiment import LSTMClassifier, Batches, load
    torch.set_num_threads(4); torch.manual_seed(0)
    train, _, test = load(HERE.parent / "data_cache" / "rnn-lstm" / "wisesight"); data = Batches(train)
    model = LSTMClassifier(len(data.ids) + 2); model.lstm = nn.RNN(64, 128, batch_first=True)
    rows = [r for r in data.encode(test) if len(r[0]) >= 101]; out = {"texts": len(rows)}

    def profile():
        g = []
        for x, n, y in data.make(rows, size=128):
            e = model.embed(x).detach().requires_grad_()
            last = model.lstm(e)[0][torch.arange(len(x)), n - 1]
            nn.functional.cross_entropy(model.out(last), y, reduction="sum").backward()
            s = e.grad.norm(dim=2)
            g.append(torch.stack([s[torch.arange(len(x)), n - 1 - k] for k in range(101)], 1))
        r = torch.cat(g); return (r / r[:, :1]).median(0).values.tolist()
    out["before"] = profile(); opt = torch.optim.Adam(model.parameters(), 2e-3); start = time.time()
    enc = data.encode(train)
    for epoch in range(2):
        for x, n, y in data.make(enc, shuffle=True):
            opt.zero_grad(); nn.functional.cross_entropy(model(x, n), y).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    out["after"] = profile(); (RUNS / "text.json").write_text(json.dumps(out)); print("text done", time.time() - start)


if len(sys.argv) > 1:
    text() if sys.argv[1] == "text" else recall(sys.argv[2], int(sys.argv[3]), int(sys.argv[4])); sys.exit()
lines = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)


say(f"recall the first of {SYMBOLS} symbols after k distractors: seeds 0-9, 2000 updates; solved = accuracy above 0.99 (chance {1 / SYMBOLS})")
for v in ("plain", "clip", "orthogonal-clip"):
    for d in DISTANCES:
        R = np.array([json.loads((RUNS / f"{v}-{d}-{s}.json").read_text()) for s in range(10)])
        say(f"  {v:16} k={d:3} solved {int((R[:, 0] > 0.99).sum()):2}/10 | accuracy {R[:, 0].round(2).tolist()} | updates with gradient norm above 1: {int(R[:, 1].sum())} of 20000")
t = json.loads((RUNS / "text.json").read_text())
say(f"median relative gradient at the character k steps before the end, {t['texts']} Thai texts of 101+ characters")
for w in ("before", "after"):
    say(f"  {w} training", {k: float(f"{t[w][k]:.2g}") for k in (1, 5, 10, 20, 50, 100)})
(HERE / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
