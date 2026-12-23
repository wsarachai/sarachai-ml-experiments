"""Numbers for /blog/first-thai-lstm.  python experiments.py run <variant> <seed>   then   python experiments.py"""
import json, sys, time
from pathlib import Path

import numpy as np
import torch
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from sentiment import LABELS, Batches, LSTMClassifier, evaluate, fit, load

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data_cache" / "rnn-lstm"
RUNS = DATA / "runs-first"; RUNS.mkdir(exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")
train, valid, test = load(DATA / "wisesight")


class ReadsPadding(LSTMClassifier):
    """The common mistake: take the output at the last column, which is padding for most texts."""

    def forward(self, x, lengths):
        return self.out(self.lstm(self.embed(x))[0][:, -1])


def words(text):
    from pythainlp.tokenize import word_tokenize
    return word_tokenize(text, engine="newmm", keep_whitespace=False)


def run(variant, seed):
    torch.set_num_threads(4); torch.manual_seed(seed)
    data = Batches(train, words, 100, 2) if variant == "words" else Batches(train)
    parts = [data.encode(p) for p in (train, valid, test)]
    model = (ReadsPadding if variant == "padding" else LSTMClassifier)(len(data.ids) + 2)
    start = time.perf_counter()
    epoch = fit(model, data.make, parts[0], parts[1])
    acc, f1 = evaluate(model, data.make(parts[2], size=256))
    r = dict(variant=variant, seed=seed, acc=acc, f1=f1, epoch=epoch, seconds=time.perf_counter() - start,
             parameters=sum(p.numel() for p in model.parameters()), vocabulary=len(data.ids))
    (RUNS / f"{variant}-{seed}.json").write_text(json.dumps(r)); print(r)


if len(sys.argv) > 1:
    run(sys.argv[2], int(sys.argv[3])); sys.exit()

lines = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)


def speed():
    """Seconds per batch with and without flushing denormal numbers, and a check against packed sequences."""
    from torch import nn
    from torch.nn.utils.rnn import pack_padded_sequence
    torch.set_num_threads(4); torch.manual_seed(0)
    data = Batches(train); rows = data.encode(train[::40]); model = LSTMClassifier(len(data.ids) + 2)
    out = {}
    for flush in (False, True, False, True):
        torch.set_flush_denormal(flush); start, k = time.perf_counter(), 0
        for x, lengths, y in data.make(rows, shuffle=True):
            nn.functional.cross_entropy(model(x, lengths), y).backward(); k += 1
        out.setdefault(flush, []).append((time.perf_counter() - start) / k)
    x, lengths, _ = next(data.make(rows))
    h = model.lstm(pack_padded_sequence(model.embed(x), lengths, batch_first=True, enforce_sorted=False))[1][0][-1]
    same = torch.allclose(model.out(h), model(x, lengths), atol=1e-5)
    say("seconds per batch of 64: normal", [round(v, 3) for v in out[False]], "flush denormals", [round(v, 3) for v in out[True]], "| packed sequence gives the same output:", same)


speed()
n = [len(t) for t, _ in train + valid + test]
say(f"train {len(train)}, validation {len(valid)}, test {len(test)}; labels", {l: sum(y == i for _, y in train + valid + test) for i, l in enumerate(LABELS)})
say(f"characters per text: median {np.median(n):.0f}, mean {np.mean(n):.0f}, longer than 200: {np.mean(np.array(n) > 200):.3f}")
X, y = [t for t, _ in train], [l for _, l in train]; Xt, yt = [t for t, _ in test], [l for _, l in test]
for name, model in (("most frequent label", DummyClassifier()),
                    ("TF-IDF 1-4 characters + logistic regression", make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=3, sublinear_tf=True), LogisticRegression(max_iter=1000, C=3)))):
    start = time.perf_counter(); g = model.fit(X, y).predict(Xt)
    say(f"{name}: accuracy {accuracy_score(yt, g):.3f}, macro F1 {f1_score(yt, g, average='macro'):.3f}, {time.perf_counter() - start:.0f} s")
    say("   F1 per label", dict(zip(LABELS, f1_score(yt, g, average=None).round(3).tolist())))
for v in ("chars", "padding", "words"):
    R = [json.loads(p.read_text()) for p in sorted(RUNS.glob(v + "-*.json"))]
    if R:
        say(f"LSTM {v}: accuracy", [round(r["acc"], 3) for r in R], f"mean {np.mean([r['acc'] for r in R]):.3f} | macro F1", [round(r["f1"], 3) for r in R], f"mean {np.mean([r['f1'] for r in R]):.3f} | best epoch", [r["epoch"] for r in R], f"| {R[0]['parameters']} parameters, vocabulary {R[0]['vocabulary']}, {np.mean([r['seconds'] for r in R]):.0f} s")
(HERE / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
