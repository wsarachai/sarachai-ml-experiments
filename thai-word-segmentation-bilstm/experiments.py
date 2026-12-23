"""Numbers for /blog/thai-word-segmentation-bilstm.
python experiments.py run     train every missing model (one at a time)
python experiments.py         score everything -> results.txt"""
import json, random, sys, time
from pathlib import Path

import numpy as np
import torch

from segment import Segmenter, fit, read_conllu, scores, spans

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data_cache" / "rnn-lstm"
RUNS = DATA / "runs-segment"; RUNS.mkdir(exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")
# name: (hidden size, both directions, training sentences, seeds). left has as many LSTM weights as both.
MODELS = {"both": (128, True, None, 5), "left": (192, False, None, 5), "both-725": (128, True, 725, 3), "both-1451": (128, True, 1451, 3)}


def data():
    return [read_conllu(DATA / "tud" / f"tud-{p}.conllu") for p in ("train", "dev", "test")]


def run():
    torch.set_num_threads(4)
    train, dev, test = data()
    for name, (hidden, both, n, seeds) in MODELS.items():
        for seed in range(seeds):
            file = RUNS / f"{name}-{seed}.json"
            if file.exists():
                continue
            random.seed(seed); torch.manual_seed(seed)
            part = random.sample(train, n) if n else train
            model = Segmenter(sorted({c for t, _ in part for c in t}), hidden, both=both)
            start = time.perf_counter()
            epoch, best = fit(model, part, dev)
            seconds = time.perf_counter() - start
            start = time.perf_counter()
            guess = [sorted(s) for s in model.cut([t for t, _ in test])]
            cut = time.perf_counter() - start
            file.write_text(json.dumps(dict(epoch=epoch, dev=best, seconds=seconds, cut=cut, weights=sum(p.numel() for p in model.parameters()), guess=guess)))
            if name == "both" and seed == 0:
                torch.save(model, RUNS / "both-0.pt")
            print(name, seed, "epoch", epoch, "dev F1", round(best, 4), round(seconds), "s", flush=True)


def tools(train):
    import openthai_nlp_core_lite as openthai
    from pythainlp.corpus.common import thai_words
    from pythainlp.tokenize import word_tokenize
    from pythainlp.util import dict_trie
    words = {t[a:b] for t, s in train for a, b in spans(t, s)}
    treebank, merged = dict_trie(words), dict_trie(set(thai_words()) | words)
    return {
        "never cut": lambda t: [t],
        "newmm": lambda t: word_tokenize(t, engine="newmm"),
        "newmm, treebank words": lambda t: word_tokenize(t, engine="newmm", custom_dict=treebank),
        "newmm, both word lists": lambda t: word_tokenize(t, engine="newmm", custom_dict=merged),
        **{f"OpenThai {u}": (lambda t, u=u: openthai.tokenize(t, unit=u)) for u in ("long", "short", "minimal")},
    }


def positions(text, tokens):
    assert "".join(tokens) == text
    return set(np.cumsum([0] + [len(k) for k in tokens[:-1]]).tolist())


def counts(pairs, guess):
    """Per sentence: right, guessed and true words, to resample sentences."""
    return np.array([(len(spans(t, s) & spans(t, g)), len(spans(t, g)), len(spans(t, s))) for (t, s), g in zip(pairs, guess)])


def f1(c):
    return 2 * c[..., 0].sum(-1) / (c[..., 1].sum(-1) + c[..., 2].sum(-1))


def found(pairs, guess, words, known):
    hit = [(a, b) in spans(t, g) for (t, s), g in zip(pairs, guess) for a, b in sorted(spans(t, s)) if (t[a:b] in words) == known]
    return np.mean(hit), len(hit)


def misses(pairs, guess):
    """Words of the treebank that were not found: joined into a longer word, cut into pieces, or cut across."""
    kinds = dict(joined=0, pieces=0, across=0)
    for (t, s), g in zip(pairs, guess):
        true, got = spans(t, s), spans(t, g)
        for a, b in true - got:
            if any(p <= a and b <= q for p, q in got):
                kinds["joined"] += 1
            elif sum(q - p for p, q in got if a <= p and q <= b) == b - a:
                kinds["pieces"] += 1
            else:
                kinds["across"] += 1
    return kinds


def summary():
    train, dev, test = data(); lines = []

    def say(s):
        print(s); lines.append(s)
    for name, p in (("train", train), ("dev", dev), ("test", test)):
        say(f"{name}: {len(p)} sentences, {sum(len(spans(*x)) for x in p)} words, {sum(len(t) for t, _ in p)} characters")
    words = {t[a:b] for t, s in train for a, b in spans(t, s)}
    files = [[l.split(" = ")[1] for l in open(DATA / "tud" / f"tud-{p}.conllu", encoding="utf-8") if l.startswith("# filename")] for p in ("train", "test")]
    new = [i for i, f in enumerate(files[1]) if f not in set(files[0])]
    say(f"test sentences whose source file is not in train: {len(new)}")
    guesses = {n: [[positions(t, f(t)) for t, _ in test]] for n, f in tools(train).items()}
    for n, (*_, seeds) in MODELS.items():
        r = [json.loads((RUNS / f"{n}-{s}.json").read_text()) for s in range(seeds)]
        guesses[n] = [[set(g) for g in x["guess"]] for x in r]
        say(f"{n}: {r[0]['weights']:,} weights, best epochs {[x['epoch'] for x in r]}, training seconds {[round(x['seconds']) for x in r]}, seconds to cut the test set {np.median([x['cut'] for x in r]):.2f}")
    C = {}
    for n, G in guesses.items():
        m = np.array([scores(test, g) for g in G]); C[n] = np.array([counts(test, g) for g in G])
        seen, unseen = (np.mean([found(test, g, words, k)[0] for g in G]) for k in (True, False))
        extra = f" sd {m[:, 3].std(ddof=1):.4f} range {m[:, 3].min():.4f}-{m[:, 3].max():.4f}" if len(G) > 1 else ""
        say(f"{n:24} characters {m[:, 0].mean():.4f} | precision {m[:, 1].mean():.4f} recall {m[:, 2].mean():.4f} F1 {m[:, 3].mean():.4f}{extra} | found: words in train {seen:.4f}, new words {unseen:.4f} | F1 on new files {np.mean([f1(c[new]) for c in C[n]]):.4f}")
    say(f"new words in the test set: {found(test, guesses['newmm'][0], words, False)[1]}")
    for n in ("newmm", "newmm, treebank words", "OpenThai short", "both"):
        k = [misses(test, g) for g in guesses[n]]
        say(f"{n:24} words missed, mean per run: " + ", ".join(f"{x} {np.mean([m[x] for m in k]):.0f}" for x in k[0]))
    rng = np.random.default_rng(0); picks = rng.integers(0, len(test), (2000, len(test)))
    for other in ("left", "newmm", "newmm, treebank words", "OpenThai short", "both-1451"):
        d = np.mean([f1(c[picks]) for c in C["both"]], 0) - np.mean([f1(c[picks]) for c in C[other]], 0)
        say(f"both - {other} F1: {np.mean([f1(c) for c in C['both']]) - np.mean([f1(c) for c in C[other]]):+.4f}, resampling test sentences: 95% interval {np.quantile(d, .025):+.4f} to {np.quantile(d, .975):+.4f}")
    (HERE / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run() if sys.argv[1:] == ["run"] else summary()
