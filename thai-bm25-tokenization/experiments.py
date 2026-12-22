"""Numbers for /blog/thai-bm25-tokenization. Data files: see ../first-thai-rag/README.md."""
import json, sys, time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from pythainlp.corpus import thai_stopwords

HERE = Path(__file__).resolve().parent
sys.path += [str(HERE.parent / "rag-evaluation"), str(HERE.parent / "first-thai-rag")]
from bm25 import BM25
from metrics import bootstrap_interval, paired_test, recall, reciprocal_rank
from tokenizers_th import characters, newmm, openthai_words, spaces

DATA = HERE.parent / "data_cache" / "thai-rag"
sys.stdout.reconfigure(encoding="utf-8")
lines = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)


say("== 1. Hand example")
toy = [["แมว", "กิน", "ปลา"], ["แมว", "แมว", "นอน"], ["หมา", "กิน", "ข้าว", "กิน", "น้ำ", "นอน"]]
for q in (["แมว"], ["กิน"], ["แมว", "กิน"]):
    say(q, [(i + 1, round(s, 3)) for i, s in BM25(toy).search(q)])

passages, questions, expected = [], [], []
for art in json.loads((DATA / "xquad.th.json").read_text(encoding="utf-8"))["data"]:
    for p in art["paragraphs"]:
        passages.append(p["context"].lstrip("\ufeff"))
        for q in p["qas"]:
            questions.append(q["question"]); expected.append(len(passages) - 1)
wiki = list(dict.fromkeys(pq.read_table(DATA / "iapp-train.parquet", columns=["context"])["context"].to_pylist()))
texts = passages + wiki


def ranks(documents, queries, k=1.2, b=0.75):
    """Same scores as bm25.BM25, computed with one matrix product so that every setting runs in seconds."""
    vocabulary = {w: j for j, w in enumerate(dict.fromkeys(w for d in documents for w in d))}
    def counts(lists):
        rows = [(i, vocabulary[w], c) for i, d in enumerate(lists) for w, c in Counter(d).items() if w in vocabulary]
        i, j, c = zip(*rows)
        return csr_matrix((np.array(c, float), (i, j)), shape=(len(lists), len(vocabulary)))
    T = counts(documents)
    length = np.array([len(d) for d in documents]); norm = k * (1 - b + b * length / length.mean())
    idf = np.log(len(documents) / np.bincount(T.indices, minlength=len(vocabulary)))
    row = np.repeat(np.arange(len(documents)), np.diff(T.indptr))
    W = csr_matrix((T.data / (norm[row] + T.data) * idf[T.indices], T.indices, T.indptr), T.shape)
    score = (counts(queries) @ W.T).toarray().round(12)
    order = np.argsort(-score, axis=1, kind="stable")[:, :10]
    return np.array([next((r for r, i in enumerate(o, 1) if i == e and score[n, i] > 0), 0) for n, (o, e) in enumerate(zip(order, expected))])


def tokens(name):
    """Cut everything once and keep it: the neural tokenizer takes most of the running time."""
    f = DATA / f"tokens-{name.replace(' ', '-')}.json"
    if not f.exists():
        t = time.perf_counter(); d = [cuts[name](x) for x in texts]; t = time.perf_counter() - t
        f.write_text(json.dumps([d, [cuts[name](x) for x in questions], t], ensure_ascii=False), encoding="utf-8")
    return json.loads(f.read_text(encoding="utf-8"))


def report(name, r, note=""):
    lo, hi = bootstrap_interval(recall(r, 5))
    say(f"{name:22} @1 {recall(r, 1).mean():.3f} @5 {recall(r, 5).mean():.3f} [{lo:.3f},{hi:.3f}] @10 {recall(r, 10).mean():.3f} MRR {reciprocal_rank(r).mean():.3f} {note}")


cuts = {"spaces": spaces, "newmm": newmm, "openthai long": openthai_words("long"),
        "openthai short": openthai_words("short"), "openthai minimal": openthai_words("minimal"),
        "2 characters": characters(2), "3 characters": characters(3), "4 characters": characters(4)}
D, Q, R = {}, {}, {}
if len(sys.argv) > 1:  # only fill the cache for one tokenizer, so that several can run side by side
    tokens(sys.argv[1]); sys.exit()
say(f"\n== 2. BM25 on {len(texts)} texts, {len(questions)} questions (k 1.2, b 0.75)")
for name, cut in cuts.items():
    D[name], Q[name], t = tokens(name)
    index = BM25(D[name]); R[name] = ranks(D[name], Q[name])
    check = [[i for i, _ in index.search(q)] for q in Q[name][:60]]
    assert [f.index(e) + 1 if e in f else 0 for f, e in zip(check, expected)] == R[name][:60].tolist()
    report(name, R[name], f"| cut {t:.1f} s, terms {len(index.postings)}, postings {sum(map(len, index.postings.values()))}, tokens per question {np.mean([len(q) for q in Q[name]]):.1f}")
say("against newmm, recall@5 and @1: difference, p")
for name in cuts:
    if name != "newmm":
        say(f"  {name:18}", *[[round(float(z), 4) for z in paired_test(recall(R['newmm'], k), recall(R[name], k))] for k in (5, 1)])

say("\n== 3. 240 passages only")
for name in cuts:
    report(name, ranks(D[name][:len(passages)], Q[name]))

say("\n== 4. Documents and questions cut differently")
for d, q in (("newmm", "openthai short"), ("newmm", "openthai long"), ("openthai short", "newmm")):
    report(f"{d} / {q}", ranks(D[d], Q[q]))

say("\n== 5. k and b")
for name in ("newmm", "3 characters"):
    for k, b in ((0, 0.75), (0.5, 0.75), (1.2, 0), (1.2, 0.4), (1.2, 0.75), (1.2, 1), (2, 0.75), (100, 0.75)):
        report(f"{name} k={k} b={b}", ranks(D[name], Q[name], k, b))

say("\n== 6. Without stop words (newmm)")
stop = thai_stopwords(); drop = lambda docs: [[w for w in d if w not in stop] for d in docs]
r = ranks(drop(D["newmm"]), drop(Q["newmm"])); report("newmm, no stop words", r)
say("p at @5, @1:", [round(paired_test(recall(R["newmm"], k), recall(r, k))[1], 4) for k in (5, 1)])

say("\n== 7. Where newmm and 3 characters disagree")
a, b = recall(R["newmm"], 5), recall(R["3 characters"], 5)
say("only newmm", int((a > b).sum()), "only 3 characters", int((b > a).sum()), "neither", int(((a == 0) & (b == 0)).sum()))
for i in np.nonzero(b > a)[0][:14]:
    say("  ", R["newmm"][i], R["3 characters"][i], "|".join(Q["newmm"][i]))
    say("       not in the passage:", [w for w in Q["newmm"][i] if w not in set(D["newmm"][expected[i]])])
P, V, W = (np.load(DATA / f"{n}.npy") for n in ("p", "q", "wiki"))
from rag import rank_of, search
e5 = np.array([rank_of(e, f) for e, f in zip(expected, search(V, np.vstack([P, W]), 10))])
say("\n== 8. BM25 with newmm against multilingual-e5-small"); report("e5-small", e5)
say("difference and p, @5, @1:", [[round(float(z), 4) for z in paired_test(recall(e5, k), recall(R["newmm"], k))] for k in (5, 1)])
grams = lambda s: {s[i:i + 3] for i in range(len(s) - 2)}
over = np.array([len(grams(q) & grams(passages[e])) / max(1, len(grams(q))) for q, e in zip(questions, expected)])
third = np.digitize(over, np.quantile(over, [1 / 3, 2 / 3]))
for g, name in enumerate(("least shared", "middle", "most shared")):
    m = third == g
    say(f"  {name:13} @1 newmm {recall(R['newmm'][m], 1).mean():.3f} 3 characters {recall(R['3 characters'][m], 1).mean():.3f} e5 {recall(e5[m], 1).mean():.3f}")
np.savez(DATA / "bm25-ranks.npz", **{k.replace(" ", "_"): v for k, v in R.items()})
(HERE / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
