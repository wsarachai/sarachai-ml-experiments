"""Numbers for /blog/dense-hybrid-retrieval. Data files and caches: see README.md."""
import json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for d in ("rag-evaluation", "first-thai-rag", "thai-bm25-tokenization"):
    sys.path.append(str(HERE.parent / d))
from bm25 import BM25
from fusion import rrf, weighted
from metrics import bootstrap_interval, paired_test, recall, reciprocal_rank
from tokenizers_th import newmm

DATA = HERE.parent / "data_cache" / "thai-rag"
sys.stdout.reconfigure(encoding="utf-8")
lines = []
DEPTH = 100


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)


say("== 1. Hand example"); a, b = ["A", "C", "B"], ["C", "D", "A"]
say(rrf([a, b]), {d: round(sum(1 / (60 + l.index(d) + 1) for l in (a, b) if d in l), 5) for d in "ABCD"})

th, en = (json.loads((DATA / f"xquad.{l}.json").read_text(encoding="utf-8"))["data"] for l in ("th", "en"))
expected, article, qid, n = [], [], [], 0
for i, art in enumerate(th):
    for p in art["paragraphs"]:
        for q in p["qas"]:
            expected.append(n); article.append(i); qid.append(q["id"])
        n += 1
expected, article = np.array(expected), np.array(article)
english = {q["id"]: q["question"] for a in en for p in a["paragraphs"] for q in p["qas"]}
english = [english[i] for i in qid]
if not (DATA / "q-en.npy").exists():
    from rag import Embedder
    np.save(DATA / "q-en.npy", Embedder(DATA / "e5").encode(english, "query: "))
P, Q, W, QE = (np.load(DATA / f"{x}.npy") for x in ("p", "q", "wiki", "q-en"))
docs, cut_questions, _ = json.loads((DATA / "tokens-newmm.json").read_text(encoding="utf-8"))
index, V = BM25(docs), np.vstack([P, W])


def dense(vectors):
    s = vectors @ V.T
    o = np.argsort(-s, axis=1, kind="stable")[:, :DEPTH]
    return [{int(d): float(s[i, d]) for d in row} for i, row in enumerate(o)]


def rank(found):
    return np.array([f.index(e) + 1 if e in f else 0 for f, e in zip(found, expected)])


def report(name, r):
    lo, hi = bootstrap_interval(recall(r, 5))
    say(f"{name:26} @1 {recall(r, 1).mean():.3f} @5 {recall(r, 5).mean():.3f} [{lo:.3f},{hi:.3f}] @10 {recall(r, 10).mean():.3f} MRR {reciprocal_rank(r).mean():.3f}")
    return r


def study(title, vectors, tokens):
    say(f"\n== {title}")
    D, B = dense(vectors), [dict(index.search(t, DEPTH)) for t in tokens]
    say("questions with no BM25 result:", sum(not x for x in B))
    out = {"dense": report("dense e5-small", rank([list(x)[:10] for x in D])), "bm25": report("BM25 newmm", rank([list(x)[:10] for x in B]))}
    for k in (1, 10, 60, 200):
        out[f"rrf{k}"] = report(f"RRF k={k}", rank([rrf([list(x), list(y)], k) for x, y in zip(D, B)]))
    out["rrf60d10"] = report("RRF k=60, 10 per list", rank([rrf([list(x)[:10], list(y)[:10]]) for x, y in zip(D, B)]))
    sweep = {a: rank([weighted(x, y, a) for x, y in zip(D, B)]) for a in np.round(np.arange(0, 1.01, 0.1), 1)}
    say("weight of dense:", " ".join(f"{a}:{recall(r, 1).mean():.3f}/{recall(r, 5).mean():.3f}" for a, r in sweep.items()))
    out["half"] = report("weighted 0.5", sweep[0.5])
    # choose the weight on the other articles only (5 groups of articles)
    fold, chosen = np.random.default_rng(0).permutation(article.max() + 1) % 5, []
    tuned = np.zeros(len(expected), int)
    for f in range(5):
        test = fold[article] == f
        best = max(sweep, key=lambda a: reciprocal_rank(sweep[a][~test]).mean())
        chosen.append(float(best)); tuned[test] = sweep[best][test]
    out["tuned"] = report("weighted, tuned elsewhere", tuned); say("  chosen weights:", chosen)
    for base in ("bm25", "dense"):
        for name in ("rrf60", "tuned"):
            say(f"  {name} minus {base}: @1, @5 and p", *[[round(float(z), 4) for z in paired_test(recall(out[base], k), recall(out[name], k))] for k in (1, 5)])
    x, y = recall(out["dense"], 5) > 0, recall(out["bm25"], 5) > 0
    say("in the first 5: both", int((x & y).sum()), "only dense", int((x & ~y).sum()), "only BM25", int((y & ~x).sum()), "neither", int((~x & ~y).sum()))
    for name in ("rrf60", "tuned"):
        z = recall(out[name], 5) > 0
        say(f"  {name}: finds", int((z & ~x & y).sum()), "of the only-BM25,", int((z & x & ~y).sum()), "of the only-dense, loses", int((~z & x & y).sum()), "of both, gains", int((z & ~x & ~y).sum()), "of neither")
    return out


thai = study("2. Thai questions", Q, cut_questions)
eng = study("3. The same questions in English, Thai passages", QE, [newmm(q) for q in english])
say("\n== 4. Half of the questions in English, half in Thai")
pick = np.random.default_rng(1).random(len(expected)) < 0.5
for name in ("dense", "bm25", "rrf60", "half"):
    report(name, np.where(pick, eng[name], thai[name]))
import re
texts = [q["question"] for a in th for p in a["paragraphs"] for q in p["qas"]]
asked = [english[i] if pick[i] else texts[i] for i in range(len(texts))]
has_thai = np.array([bool(re.search("[\u0e00-\u0e7f]", q)) for q in asked])
say("asked in English:", int(pick.sum()), "| sent to hybrid because the question has Thai letters:", int(has_thai.sum()))
routed = report("Thai letters: 0.5, else dense", np.where(has_thai, np.where(pick, eng["half"], thai["half"]), np.where(pick, eng["dense"], thai["dense"])))
alone = np.where(pick, eng["dense"], thai["dense"])
say("  minus dense: @1, @5 and p", *[[round(float(z), 4) for z in paired_test(recall(alone, k), recall(routed, k))] for k in (1, 5)])
say("example:", english[0], "|", th[0]["paragraphs"][0]["qas"][0]["question"])
say("where BM25 finds and dense does not, and the reverse (first 5):")
for x, y in (("bm25", "dense"), ("dense", "bm25")):
    for i in np.nonzero((recall(thai[x], 1) > 0) & (recall(thai[y], 5) == 0))[0][:6]:
        say("  ", x, thai[x][i], y, thai[y][i], texts[i])
(HERE / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
