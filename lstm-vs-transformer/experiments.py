"""Numbers for /blog/lstm-vs-transformer.
python experiments.py baseline | tune | text | recall | speed  (tune, text and recall skip runs that are already saved)
python experiments.py                                   summary -> results.txt"""
import json, pickle, sys, time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from tiny_transformer import TinyTransformer

HERE = Path(__file__).resolve().parent
for folder in ("first-thai-lstm", "lstm-vs-gru"):
    sys.path.append(str(HERE.parent / folder))
from compare import compare
from sentiment import LABELS, Batches, LSTMClassifier, evaluate, fit, load

DATA = HERE.parent / "data_cache" / "rnn-lstm"
RUNS = DATA / "runs-transformer"; RUNS.mkdir(exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")
TUNE_SEEDS = (100, 101)
SEEDS, RATES, SIZES = range(10), (5e-4, 1e-3, 2e-3), (1000, 4000, 21388)
VARIANTS = ("lstm", "lstm-mean", "transformer", "transformer-nopos")
BUDGET = {1000: dict(epochs=60, patience=10), 4000: dict(epochs=30, patience=5), 21388: dict(epochs=10, patience=2)}


class LSTMMean(LSTMClassifier):
    """The same LSTM, read as the mean of its states instead of the last one."""

    def forward(self, x, lengths):
        states, _ = self.lstm(self.embed(x))
        keep = torch.arange(x.shape[1]) < lengths[:, None]
        return self.out((states * keep[:, :, None]).sum(1) / lengths[:, None])


def build(variant, vocabulary):
    if variant.startswith("lstm"):
        return (LSTMMean if variant == "lstm-mean" else LSTMClassifier)(vocabulary)
    return TinyTransformer(vocabulary, len(LABELS), use_positions=variant != "transformer-nopos")


def subset(train, size):
    """The first `size` texts of one fixed shuffle, so small sets sit inside larger ones."""
    return train if size >= len(train) else [train[i] for i in np.random.default_rng(0).permutation(len(train))[:size]]


def encoded(size):
    """Words by newmm, 100 per text, seen at least twice in the training part that is used."""
    cache = RUNS / f"encoded-{size}.pkl"
    if not cache.exists():
        from pythainlp.tokenize import word_tokenize
        train, valid, test = load(DATA / "wisesight"); train = subset(train, size)
        data = Batches(train, lambda s: word_tokenize(s, engine="newmm", keep_whitespace=False), 100, 2)
        cache.write_bytes(pickle.dumps((len(data.ids) + 2, [[(x.tolist(), y) for x, y in data.encode(p)] for p in (train, valid, test)])))
    vocabulary, parts = pickle.loads(cache.read_bytes())
    return vocabulary, [[(torch.tensor(x), y) for x, y in p] for p in parts]


def run(variant, size, seed, lr, name):
    file = RUNS / f"{name}.json"
    if file.exists():
        return
    vocabulary, (train, valid, test) = encoded(size); torch.manual_seed(seed)
    model = build(variant, vocabulary); start = time.perf_counter()
    epoch = fit(model, Batches.make, train, valid, lr=lr, **BUDGET[size]); seconds = time.perf_counter() - start
    _, f1 = evaluate(model, Batches.make(valid, size=256))
    with torch.no_grad():
        guess = [g for x, n, _ in Batches.make(test, size=256) for g in model(x, n).argmax(1).tolist()]
    file.write_text(json.dumps(dict(epoch=epoch, seconds=seconds, valid_f1=f1, guess=guess, vocabulary=vocabulary)))
    print(name, epoch, round(f1, 3), round(seconds), flush=True)


def tune():
    """Learning rate per model on the validation set only, with seeds that are not used later."""
    for v in VARIANTS[:3]:
        for lr in RATES:
            for seed in TUNE_SEEDS:
                run(v, 21388, seed, lr, f"tune-{v}-{lr}-{seed}")


def rates():
    mean = {v: {lr: np.mean([json.loads((RUNS / f"tune-{v}-{lr}-{s}.json").read_text())["valid_f1"] for s in TUNE_SEEDS]) for lr in RATES} for v in VARIANTS[:3]}
    best = {v: max(m, key=m.get) for v, m in mean.items()}; best["transformer-nopos"] = best["transformer"]
    return best, mean


def text():
    best, _ = rates()
    for seed in SEEDS:
        for size in SIZES:
            for v in VARIANTS:
                old = DATA / "runs-gru" / f"lstm-{seed}.json"
                if v == "lstm" and size == 21388 and best[v] == 2e-3 and old.exists():      # the identical run of ../lstm-vs-gru
                    (RUNS / f"text-{v}-{size}-{seed}.json").write_text(old.read_text())
                if v != "transformer-nopos" or (size == 21388 and seed < 5):
                    run(v, size, seed, best[v], f"text-{v}-{size}-{seed}")


class RecallTransformer(TinyTransformer):
    """Read only the last position, as the LSTM in ../lstm-gates does, so the answer must travel there."""

    def forward(self, x):
        return self.out(self.states(x + 1, torch.full((len(x),), x.shape[1]))[0][:, -1])


def recall():
    """The task of ../lstm-gates: name the first of 8 symbols after k distractors, 2,000 updates."""
    for seed in SEEDS:
        for k in (20, 40, 80):
            file = RUNS / f"recall-{k}-{seed}.json"
            if file.exists():
                continue
            torch.manual_seed(seed); model = RecallTransformer(17, 8); opt = torch.optim.Adam(model.parameters(), 1e-3)

            def batch(n):
                y = torch.randint(8, (n,))
                return torch.cat([y[:, None], torch.randint(8, 16, (n, k))], 1), y
            for _ in range(2000):
                x, y = batch(64)
                opt.zero_grad(); nn.functional.cross_entropy(model(x), y).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            model.eval(); x, y = batch(2000)
            with torch.no_grad():
                acc = np.mean([(model(a).argmax(1) == b).float().mean().item() for a, b in zip(x.split(200), y.split(200))])
            file.write_text(json.dumps(acc)); print("recall", k, seed, acc, flush=True)


def speed(lengths=(25, 50, 100, 200, 400, 800), repeats=12):
    """Median seconds for one training step on 32 random texts without padding, the models taking turns."""
    torch.manual_seed(0); models = {v: build(v, 15201) for v in ("lstm", "transformer")}; out = {}
    for n in lengths:
        took = {v: [] for v in models}
        for i in range(repeats + 2):
            x, y = torch.randint(2, 15201, (32, n)), torch.randint(4, (32,))
            for v, m in models.items():
                m.train(); m.zero_grad(); start = time.perf_counter()
                nn.functional.cross_entropy(m(x, torch.full((32,), n)), y).backward()
                if i > 1:
                    took[v].append(time.perf_counter() - start)
        out[n] = {v: float(np.median(t)) for v, t in took.items()}; print(n, out[n], flush=True)
    old = json.loads((RUNS / "speed.json").read_text()) if (RUNS / "speed.json").exists() else []
    (RUNS / "speed.json").write_text(json.dumps(old + [out]))


def baseline():
    """TF-IDF and logistic regression of ../first-thai-lstm on the same training subsets."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    train, _, test = load(DATA / "wisesight"); out = {}
    for size in SIZES:
        X, y = zip(*subset(train, size))
        model = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=3, sublinear_tf=True), LogisticRegression(max_iter=1000, C=3))
        out[size] = model.fit(X, y).predict([t for t, _ in test]).tolist()
    (RUNS / "baseline.json").write_text(json.dumps(out))


def both_ways(truth, A, B, draws=1000):
    """95% interval of the macro F1 difference B - A when the test texts and the seeds are both resampled."""
    rng = np.random.default_rng(0); k = len(LABELS); d = []

    def f1(t, g):
        c = np.bincount(t * k + g, minlength=k * k).reshape(k, k)
        return (2 * np.diag(c) / np.maximum(c.sum(0) + c.sum(1), 1)).mean()
    for _ in range(draws):
        p = rng.integers(0, len(truth), len(truth))
        a, b = (np.mean([f1(truth[p], G[i][p]) for i in rng.integers(0, len(G), len(G))]) for G in (A, B))
        d.append(b - a)
    return np.quantile(d, [.025, .975])


def summary():
    lines = []

    def say(s):
        print(s); lines.append(s)
    truth = np.array([y for _, y in encoded(1000)[1][2]])
    best, mean = rates()
    say("learning rate, mean validation macro F1 of 2 seeds: " + "; ".join(f"{v} " + ", ".join(f"{lr:g}: {m:.3f}" for lr, m in r.items()) + f" -> {best[v]:g}" for v, r in mean.items()))
    base = json.loads((RUNS / "baseline.json").read_text()); score = {}
    for size in SIZES:
        g = g0 = np.array(base[str(size)]); guesses = {}
        say(f"--- {size} training texts (same {len(truth)} test texts)")
        say(f"{'TF-IDF':18} macro F1 {f1_score(truth, g, average='macro'):.3f} | accuracy {(g == truth).mean():.3f}")
        for v in VARIANTS:
            runs = [json.loads(f.read_text()) for s in SEEDS if (f := RUNS / f"text-{v}-{size}-{s}.json").exists()]
            if not runs:
                continue
            G = [np.array(r["guess"]) for r in runs]
            f1 = np.array([f1_score(truth, g, average="macro") for g in G]); acc = np.array([(g == truth).mean() for g in G])
            score[v, size] = f1, acc; guesses[v] = G
            say(f"{v:18} macro F1 mean {f1.mean():.3f} sd {f1.std(ddof=1):.3f} range {f1.min():.3f}-{f1.max():.3f} | accuracy mean {acc.mean():.3f} sd {acc.std(ddof=1):.3f} | {len(runs)} seeds, best epochs {[r['epoch'] for r in runs]}")
        # Added after seeing the scores: which label the differences come from.
        say(f"  F1 per label {LABELS}: TF-IDF {f1_score(truth, g0, average=None).round(3).tolist()}; " + "; ".join(f"{v} {np.mean([f1_score(truth, g, average=None) for g in G], 0).round(3).tolist()}" for v, G in guesses.items()))
        low, high = both_ways(truth, [g0], guesses["transformer"])
        say(f"  transformer - TF-IDF macro F1: {score['transformer', size][0].mean() - f1_score(truth, g0, average='macro'):+.4f}, test texts and seeds resampled: [{low:+.4f}, {high:+.4f}]")
        for a, b in (("lstm", "transformer"), ("lstm-mean", "transformer"), ("lstm", "lstm-mean"), ("transformer", "transformer-nopos")):
            if (b, size) in score:
                for i, name in enumerate(("macro F1", "accuracy")):
                    d, low, high, wins = compare(score[a, size][i], score[b, size][i])
                    say(f"  {b} - {a} {name}: {d:+.4f} [{low:+.4f}, {high:+.4f}], one run wins in {wins:.0%} of pairs")
                low, high = both_ways(truth, guesses[a], guesses[b])
                say(f"  {b} - {a} macro F1, test texts and seeds resampled: [{low:+.4f}, {high:+.4f}]")
    say("--- recall the first of 8 symbols after k distractors, 2000 updates, solved = accuracy above 0.99")
    for k in (20, 40, 80):
        a = np.array([json.loads((RUNS / f"recall-{k}-{s}.json").read_text()) for s in SEEDS])
        say(f"  transformer k={k:3} solved {int((a > 0.99).sum())}/{len(a)} | {a.round(3).tolist()}")
    say("--- seconds per training step, 32 texts, CPU with 4 threads: median of 12 steps in each round, then the range over rounds")
    rounds = json.loads((RUNS / "speed.json").read_text())
    for n in rounds[0]:
        r = [x[n]["transformer"] / x[n]["lstm"] for x in rounds]
        say(f"  {n:>4} tokens: " + ", ".join(f"{v} {np.median([x[n][v] for x in rounds]):.3f}" for v in rounds[0][n]) + f" | transformer / lstm {min(r):.1f}-{max(r):.1f} ({len(rounds)} rounds)")
    (HERE / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    torch.set_num_threads(4)
    for task in sys.argv[1:]:
        dict(tune=tune, text=text, recall=recall, speed=speed, baseline=baseline)[task]()
    if len(sys.argv) == 1:
        summary()
