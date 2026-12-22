"""Numbers for /blog/first-thai-rag. Needs the files listed in README.md under data_cache/thai-rag/."""
import json, sys, time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer

from rag import Embedder, make_prompt, mrr, rank_of, recall_at, search

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data_cache" / "thai-rag"
sys.stdout.reconfigure(encoding="utf-8")
lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    lines.append(s)


passages, questions, expected, answers, doc = [], [], [], [], []
for d, article in enumerate(json.loads((DATA / "xquad.th.json").read_text(encoding="utf-8"))["data"]):
    for p in article["paragraphs"]:
        passages.append(p["context"].lstrip("\ufeff")); doc.append(d)
        for q in p["qas"]:
            questions.append(q["question"]); expected.append(len(passages) - 1); answers.append(q["answers"][0]["text"])
expected, doc = np.array(expected), np.array(doc)
wiki = list(dict.fromkeys(pq.read_table(DATA / "iapp-train.parquet", columns=["context"])["context"].to_pylist()))
say("XQuAD Thai:", len(set(doc)), "articles", len(passages), "passages", len(questions), "questions | extra Thai Wikipedia texts:", len(wiki))
say("passage length, characters: median", int(np.median([len(p) for p in passages])), "max", max(map(len, passages)))

e = Embedder(DATA / "e5")
n_tok = np.array([len(t.ids) for t in e.tokenizer.encode_batch(["passage: " + p for p in passages], padding=None, truncation=None)])
say("passage tokens: median", int(np.median(n_tok)), "max", n_tok.max(), "| longer than 512:", int((n_tok > 512).sum()))
cut = n_tok > 512


def cached(name, make):
    f = DATA / f"{name}.npy"
    if not f.exists():
        t = time.perf_counter(); v = make(); np.save(f, v)
        f.with_suffix(".time.txt").write_text(f"{len(v)} texts in {time.perf_counter() - t:.1f} s")
    say(f"   embedded {name}: {f.with_suffix('.time.txt').read_text().strip()} (first run)")
    return np.load(f)


P = cached("p", lambda: e.encode(passages, "passage: "))
Q = cached("q", lambda: e.encode(questions, "query: "))
say("vector size", P.shape[1])


def report(name, ranks):
    say(f"{name:44} recall@1 {recall_at(ranks, 1):.3f} @3 {recall_at(ranks, 3):.3f} @5 {recall_at(ranks, 5):.3f} @10 {recall_at(ranks, 10):.3f} MRR@10 {mrr(ranks):.3f}")


ranks_of = lambda found: np.array([rank_of(x, f) for x, f in zip(expected, found)])
say("\n== 1. Retrieval on 240 passages")
found = search(Q, P, 10); ranks = ranks_of(found)
report("e5-small with prefixes", ranks)
P0 = cached("p-noprefix", lambda: e.encode(passages, "")); Q0 = cached("q-noprefix", lambda: e.encode(questions, ""))
report("e5-small without prefixes", ranks_of(search(Q0, P0, 10)))
tf = TfidfVectorizer(analyzer="char", ngram_range=(3, 3)).fit(passages)
report("baseline: TF-IDF on 3 characters", ranks_of(search(tf.transform(questions).toarray(), tf.transform(passages).toarray(), 10)))
say(f"random guess: recall@5 {5 / len(passages):.3f}")

say("\n== 2. The same questions in a larger collection")
W = cached("wiki", lambda: e.encode(wiki, "passage: "))
order = np.random.default_rng(0).permutation(len(wiki))
for extra in (0, 240, 760, len(wiki)):
    more = [wiki[j] for j in order[:extra]]
    both = {"e5-small": ranks_of(search(Q, np.vstack([P, W[order[:extra]]]), 10))}
    v = TfidfVectorizer(analyzer="char", ngram_range=(3, 3), dtype=np.float32).fit(passages + more)
    s = (v.transform(questions) @ v.transform(passages + more).T).toarray()
    both["3 characters"] = ranks_of(np.argsort(-s, axis=1, kind="stable")[:, :10])
    for name, x in both.items():
        report(f"{len(passages) + extra} passages, {name}", x)
    a, b = both["e5-small"] == 1, both["3 characters"] == 1
    say(f"   first place: only e5 {int((a & ~b).sum())}, only 3 characters {int((b & ~a).sum())}, neither {int((~a & ~b).sum())}")

say("\n== 3. What the misses look like (240 passages)")
miss1 = ranks != 1
say("not first:", int(miss1.sum()), "| first result is from the same article:", int((doc[found[:, 0]] == doc[expected])[miss1].sum()))
say("not in the first 5:", int(((ranks == 0) | (ranks > 5)).sum()), "| not in the first 10:", int((ranks == 0).sum()))
say("recall@1 where the passage is not cut:", round(recall_at(ranks[~cut[expected]], 1), 3), "n =", int((~cut[expected]).sum()))
say("recall@1 where the passage is cut at 512 tokens:", round(recall_at(ranks[cut[expected]], 1), 3) if cut[expected].any() else "none", "n =", int(cut[expected].sum()))
for i in np.nonzero((ranks == 0) | (ranks > 5))[0][:6]:
    say("  Q:", questions[i], "| answer:", answers[i], "| rank", ranks[i])

say("\n== 4. Ceiling for the answer: the exact answer text is in the retrieved passages")
hit = lambda k: np.mean([any(a in passages[j] for j in f[:k]) for a, f in zip(answers, found)])
say({k: round(float(hit(k)), 3) for k in (1, 3, 5, 10)})
say("answer text present in its own passage:", round(float(np.mean([a in passages[x] for a, x in zip(answers, expected)])), 3))
size = np.array([sum(n_tok[f[:k]].sum() for f in found) / len(found) for k in (1, 3, 5, 10)])
say("mean context size in tokens for k = 1, 3, 5, 10:", size.round().astype(int).tolist())

say("\n== 5. Uncertainty and speed")
rng = np.random.default_rng(0); arts = [np.nonzero(doc[expected] == d)[0] for d in range(doc.max() + 1)]
boot = [recall_at(ranks[np.concatenate([arts[j] for j in rng.integers(0, len(arts), len(arts))])], 5) for _ in range(2000)]
say("recall@5, 95% interval, resampling whole articles:", np.percentile(boot, [2.5, 97.5]).round(3).tolist())
t = time.perf_counter()
for q in questions[:100]:
    e.encode([q], "query: ")
say(f"one question: embedding {(time.perf_counter() - t) * 10:.1f} ms")
A = np.vstack([P, W]); t = time.perf_counter()
for v in Q[:200]:
    search(v[None], A, 5)
say(f"exact search over {len(A)} vectors: {(time.perf_counter() - t) * 5:.2f} ms")
say("\n== 6. Example"); i = 0
say(make_prompt(questions[i], [passages[j][:120] + "…" for j in found[i, :2]])); say("expected answer:", answers[i], "| rank", ranks[i])
(HERE / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
