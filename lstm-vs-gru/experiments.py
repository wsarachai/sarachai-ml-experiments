"""Numbers for /blog/lstm-vs-gru.  python experiments.py run <lstm|gru128|gru152> <seed>   then   python experiments.py"""
import json, pickle, sys, time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from compare import compare, parameters

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "first-thai-lstm"))
from sentiment import LABELS, Batches, LSTMClassifier, fit, load

DATA = HERE.parent / "data_cache" / "rnn-lstm"
RUNS = DATA / "runs-gru"; RUNS.mkdir(exist_ok=True)
CACHE = RUNS / "encoded.pkl"
SEEDS = range(10)
sys.stdout.reconfigure(encoding="utf-8")


class GRUClassifier(LSTMClassifier):
    """The classifier of ../first-thai-lstm with the recurrent layer replaced."""

    def __init__(self, vocabulary, hidden, embedding=64, classes=len(LABELS)):
        super().__init__(vocabulary, embedding, hidden, classes)
        self.lstm = nn.GRU(embedding, hidden, batch_first=True)


def encoded():
    """Word-level data as in ../first-thai-lstm: newmm, 100 words, words seen at least twice."""
    if not CACHE.exists():
        from pythainlp.tokenize import word_tokenize
        train, valid, test = load(DATA / "wisesight")
        data = Batches(train, lambda s: word_tokenize(s, engine="newmm", keep_whitespace=False), 100, 2)
        CACHE.write_bytes(pickle.dumps((len(data.ids) + 2, [[(x.tolist(), y) for x, y in data.encode(p)] for p in (train, valid, test)])))
    vocabulary, parts = pickle.loads(CACHE.read_bytes())
    return vocabulary, [[(torch.tensor(x), y) for x, y in p] for p in parts]


def run(variant, seed):
    torch.set_num_threads(3)
    vocabulary, (train, valid, test) = encoded()
    torch.manual_seed(seed)
    model = LSTMClassifier(vocabulary) if variant == "lstm" else GRUClassifier(vocabulary, int(variant[3:]))
    start = time.perf_counter()
    epoch = fit(model, Batches.make, train, valid)
    seconds = time.perf_counter() - start
    model.eval()
    with torch.no_grad():
        guess = [g for x, n, _ in Batches.make(test, size=256) for g in model(x, n).argmax(1).tolist()]
    (RUNS / f"{variant}-{seed}.json").write_text(json.dumps(dict(epoch=epoch, seconds=seconds, guess=guess)))
    print(variant, seed, epoch, round(seconds), flush=True)


def class_f1(truth, guess, k=len(LABELS)):
    c = np.bincount(truth * k + guess, minlength=k * k).reshape(k, k)
    return 2 * np.diag(c) / np.maximum(c.sum(0) + c.sum(1), 1)


def summary():
    truth = np.array([y for _, y in encoded()[1][2]]); lines = []

    def say(s):
        print(s); lines.append(s)
    runs = {v: [json.loads((RUNS / f"{v}-{s}.json").read_text()) for s in SEEDS] for v in ("lstm", "gru128", "gru152")}
    guess = {v: np.array([r["guess"] for r in rs]) for v, rs in runs.items()}
    f1 = {v: np.array([f1_score(truth, g, average="macro") for g in G]) for v, G in guess.items()}
    acc = {v: (G == truth).mean(1) for v, G in guess.items()}
    for v in runs:
        for name, m in (("macro F1", f1[v]), ("accuracy", acc[v])):
            say(f"{v:6} {name}: mean {m.mean():.3f} sd {m.std(ddof=1):.3f} range {m.min():.3f}-{m.max():.3f} | {m.round(3).tolist()}")
        say(f"{v:6} best epochs {[r['epoch'] for r in runs[v]]}")
    rng = np.random.default_rng(0); picks = rng.integers(0, len(truth), (1000, len(truth)))
    for v in ("gru128", "gru152"):
        for name, m in (("macro F1", f1), ("accuracy", acc)):
            d, low, high, wins = compare(m["lstm"], m[v])
            say(f"{v} - lstm {name}: {d:+.4f}, 95% interval over seeds {low:+.4f} to {high:+.4f}; one GRU run beats one LSTM run in {wins:.0%} of 100 pairs")
        d = [(guess[v][:, p] == truth[p]).mean() - (guess["lstm"][:, p] == truth[p]).mean() for p in picks]
        say(f"{v} - lstm accuracy, resampling the test texts (seeds fixed): 95% interval {np.quantile(d, .025):+.4f} to {np.quantile(d, .975):+.4f}")
    # Added after seeing the scores: which label the macro F1 difference comes from, and what the test texts add to it.
    per = {v: np.array([class_f1(truth, g) for g in G]) for v, G in guess.items()}
    say("texts per label in the test set: " + ", ".join(f"{n} {c}" for n, c in zip(LABELS, np.bincount(truth))))
    for v in per:
        say(f"{v:6} F1 per label: " + ", ".join(f"{n} {m:.3f} (sd {sd:.3f})" for n, m, sd in zip(LABELS, per[v].mean(0), per[v].std(0, ddof=1))))
    for v in ("gru128", "gru152"):
        d = per[v].mean(0) - per["lstm"].mean(0)
        say(f"{v} - lstm share of the macro F1 difference: " + ", ".join(f"{n} {x:.0%}" for n, x in zip(LABELS, d / d.sum())))
    # f[v][i, s] is the macro F1 of seed s on resampled test set i; the seeds are then resampled too.
    f = {v: np.array([[class_f1(truth[p], g[p]).mean() for g in G] for p in picks]) for v, G in guess.items()}
    n = len(SEEDS); row = np.arange(len(picks))[:, None]
    for v in ("gru128", "gru152"):
        d = f[v].mean(1) - f["lstm"].mean(1)
        both = f[v][row, rng.integers(0, n, (len(picks), n))].mean(1) - f["lstm"][row, rng.integers(0, n, (len(picks), n))].mean(1)
        for name, x in (("test texts (seeds fixed)", d), ("test texts and seeds", both)):
            say(f"{v} - lstm macro F1, resampling the {name}: 95% interval {np.quantile(x, .025):+.4f} to {np.quantile(x, .975):+.4f}")
    (HERE / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def speed(threads=4, repeats=30):
    """Median seconds for one training step on the same batch, layers taking turns."""
    torch.set_num_threads(threads); vocabulary, (train, _, _) = encoded(); torch.manual_seed(0)
    models = {"lstm": LSTMClassifier(vocabulary), "gru128": GRUClassifier(vocabulary, 128), "gru152": GRUClassifier(vocabulary, 152)}
    took = {v: [] for v in models}
    batches = [b for _, b in zip(range(repeats), Batches.make(train, shuffle=True))]
    for x, n, y in batches:
        for v, m in models.items():
            start = time.perf_counter(); nn.functional.cross_entropy(m(x, n), y).backward(); took[v].append(time.perf_counter() - start)
    s = "seconds per training step (median of 30, same batches): " + ", ".join(f"{v} {np.median(t):.3f}" for v, t in took.items())
    print(s); (HERE / "speed.txt").write_text(s + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        run(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1:2] == ["speed"]:
        speed()
    else:
        summary()
