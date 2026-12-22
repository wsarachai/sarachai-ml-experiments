"""Numbers for /blog/rag-evaluation. Uses the vectors cached by ../first-thai-rag/experiments.py."""
import json, sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "first-thai-rag"))
from metrics import bootstrap_interval, ndcg, paired_test, recall, reciprocal_rank
from rag import rank_of, search

DATA = HERE.parent / "data_cache" / "thai-rag"
sys.stdout.reconfigure(encoding="utf-8")
lines = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)


say("== 1. Hand example"); say("ndcg:", round(ndcg([0, 2, 1], [2, 1]), 4), "| ranks 1, 3, none: MRR", round(reciprocal_rank([1, 3, 0]).mean(), 4))

say("\n== 2. The site's own 56 questions, before and after the change")
site = json.loads((HERE / "site_ranks.json").read_text())
b, a = (np.array([r[k] or 0 for r in site]) for k in ("before", "after"))
kinds = np.array([r["type"] for r in site])
for name, r in (("before", b), ("after", a)):
    say(name, "recall@6", round(recall(r, 6).mean(), 4), "95%", bootstrap_interval(recall(r, 6)).round(3), "| hit@1", round(recall(r, 1).mean(), 4), "| MRR@6", round(reciprocal_rank(r, 6).mean(), 4))
for t in ("semantic", "mixed", "exact"):
    say("  ", t, int((kinds == t).sum()), "recall@6 after", round(recall(a[kinds == t], 6).mean(), 3), "hit@1 after", round(recall(a[kinds == t], 1).mean(), 3))
say("better:", int((recall(a, 6) > recall(b, 6)).sum()), "worse:", int((recall(a, 6) < recall(b, 6)).sum()), "| difference and p:", [round(float(x), 4) for x in paired_test(recall(b, 6), recall(a, 6))])

passages, questions, expected, doc = [], [], [], []
for d, art in enumerate(json.loads((DATA / "xquad.th.json").read_text(encoding="utf-8"))["data"]):
    for p in art["paragraphs"]:
        passages.append(p["context"].lstrip("\ufeff")); doc.append(d)
        for q in p["qas"]:
            questions.append(q["question"]); expected.append(len(passages) - 1)
expected, doc = np.array(expected), np.array(doc)
wiki = list(dict.fromkeys(pq.read_table(DATA / "iapp-train.parquet", columns=["context"])["context"].to_pylist()))
P, Q, W = (np.load(DATA / f"{n}.npy") for n in ("p", "q", "wiki"))
to_ranks = lambda found: np.array([rank_of(e, f) for e, f in zip(expected, found)])
e5 = to_ranks(search(Q, np.vstack([P, W]), 10))
v = TfidfVectorizer(analyzer="char", ngram_range=(3, 3), dtype=np.float32).fit(passages + wiki)
S = (v.transform(questions) @ v.transform(passages + wiki).T).toarray()
tri = to_ranks(np.argsort(-S, axis=1, kind="stable")[:, :10])

say("\n== 3. Two systems on 1,190 questions,", len(passages) + len(wiki), "texts")
for name, r in (("e5-small", e5), ("3 characters", tri)):
    say(f"{name:13} recall@1 {recall(r, 1).mean():.4f} recall@5 {recall(r, 5).mean():.4f} {bootstrap_interval(recall(r, 5)).round(3)} MRR@10 {reciprocal_rank(r).mean():.4f}")
x, y = recall(e5, 5), recall(tri, 5)
say("recall@5: only 3 characters", int((y > x).sum()), "only e5", int((x > y).sum()), "| difference and p:", [round(float(z), 4) for z in paired_test(x, y)])
say("recall@1 difference and p:", [round(float(z), 4) for z in paired_test(recall(e5, 1), recall(tri, 1))])
art = doc[expected]; dd = y - x
rng = np.random.default_rng(0); groups = [np.nonzero(art == g)[0] for g in range(art.max() + 1)]
boot = lambda pick: np.percentile([dd[pick()].mean() for _ in range(5000)], [2.5, 97.5]).round(4).tolist()
say("95% interval of the difference: questions", boot(lambda: rng.integers(0, len(dd), len(dd))), "| whole articles", boot(lambda: np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])))

say("\n== 4. What a smaller question set would have said (2,000 random sets of each size)")
for n in (10, 20, 50, 100, 200, 500):
    D = np.array([dd[rng.choice(len(dd), n, replace=False)].mean() for _ in range(2000)])
    R = np.array([x[rng.choice(len(x), n, replace=False)].mean() for _ in range(2000)])
    sig = np.mean([paired_test(np.zeros(n), dd[rng.choice(len(dd), n, replace=False)], 500, i)[1] < 0.05 for i in range(300)])
    say(f"n={n:4} 3 characters ahead {np.mean(D > 0):.3f} tie {np.mean(D == 0):.3f} e5 ahead {np.mean(D < 0):.3f} | e5 recall@5 in 95% of sets {np.percentile(R, 2.5):.3f}-{np.percentile(R, 97.5):.3f} | p<0.05 in {sig:.2f}")

say("\n== 5. Questions that repeat the passage's wording, and questions that don't")
grams = lambda s: {s[i:i + 3] for i in range(len(s) - 2)}
over = np.array([len(grams(q) & grams(passages[e])) / max(1, len(grams(q))) for q, e in zip(questions, expected)])
cut = np.quantile(over, [1 / 3, 2 / 3]); third = np.digitize(over, cut)
say("share of the question's 3-character groups found in the passage, thirds split at", cut.round(3).tolist())
for g, name in enumerate(("least shared", "middle", "most shared")):
    m = third == g
    say(f"{name:13} n={int(m.sum())} e5 recall@1 {recall(e5[m], 1).mean():.3f} @5 {recall(e5[m], 5).mean():.3f} | 3 characters @1 {recall(tri[m], 1).mean():.3f} @5 {recall(tri[m], 5).mean():.3f}")
    say("     recall@1, 3 characters minus e5, and p:", [round(float(z), 4) for z in paired_test(recall(e5[m], 1), recall(tri[m], 1))])
for g in (0, 2):
    i = np.nonzero(third == g)[0][5]; say("  example:", questions[i], round(over[i], 2))
(HERE / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
