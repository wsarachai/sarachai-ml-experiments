"""Numbers for /blog/thai-chunking-for-rag. Data files and caches: see README.md."""
import json, sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
for d in ("rag-evaluation", "first-thai-rag", "thai-bm25-tokenization"):
    sys.path.append(str(HERE.parent / d))
from bm25 import BM25
from chunking import pack, phrases, sentences, words
from metrics import bootstrap_interval, paired_test
from tokenizers_th import newmm

DATA = HERE.parent / "data_cache" / "thai-rag"
CACHE = DATA / "chunks"; CACHE.mkdir(exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")
lines, BUDGET = [], 1600


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)


docs, breaks, questions, gold = [], [], [], []
for d, art in enumerate(json.loads((DATA / "xquad.th.json").read_text(encoding="utf-8"))["data"]):
    text, edges = "", []
    for p in art["paragraphs"]:
        edges.append(len(text))
        for q in p["qas"]:
            a = q["answers"][0]; s = len(text) + a["answer_start"]
            questions.append(q["question"]); gold.append((d, s, s + len(a["text"])))
        text += p["context"] + "\n"
    docs.append(text); breaks.append(edges + [len(text)])
wiki = list(dict.fromkeys(pq.read_table(DATA / "iapp-train.parquet", columns=["context"])["context"].to_pylist()))


f = CACHE / "sentences.json"
if not f.exists():
    f.write_text(json.dumps([sentences(t) for t in docs + wiki], ensure_ascii=False), encoding="utf-8")
SENT = json.loads(f.read_text(encoding="utf-8"))
assert all("".join(u) == t for u, t in zip(SENT, docs + wiki))
everything = docs + wiki
WORDS = [words(t) for t in everything]
assert all("".join(u) == t for u, t in zip(WORDS, everything))


def chunks(name):
    """name: method-size or method-size-overlap; returns (document, start, end) for every chunk."""
    method, *n = name.split("-"); size, overlap = int(n[0]) if n else 0, int(n[1]) if len(n) > 1 else 0
    out = []
    for i, t in enumerate(everything):
        if method == "paragraph":
            e = breaks[i] if i < len(docs) else [0, len(t)]; spans = list(zip(e, e[1:]))
        else:
            units = {"chars": list(t), "words": WORDS[i], "phrases": phrases(t), "sentences": SENT[i]}[method]
            spans = pack(units, size, overlap)
        out += [(i, a, b) for a, b in spans]
    return out


def judge(ranked, C):
    """1 if a retrieved chunk holds the whole answer, taking chunks in order while they fit in the budget."""
    out = []
    for order, (d, s, e) in zip(ranked, gold):
        used, hit = 0, 0.0
        for j in order:
            i, a, b = C[j]
            if used and used + b - a > BUDGET:
                break
            used += b - a
            if i == d and a <= s and e <= b:
                hit = 1.0; break
        out.append(hit)
    return np.array(out)


def lead(i):
    return SENT[i][0].strip()[:120] + " "


def sparse(C, tokens, prefix=False):
    index = BM25([(newmm(lead(i)) if prefix else []) + newmm(everything[i][a:b]) for i, a, b in C])
    return [[j for j, _ in index.search(t, 60)] for t in tokens]


def dense(name, C, prefix=False):
    f = CACHE / f"e5-{name}{'-lead' if prefix else ''}.npy"
    if not f.exists():
        from rag import Embedder
        np.save(f, Embedder(DATA / "e5").encode([(lead(i) if prefix else "") + everything[i][a:b] for i, a, b in C], "passage: "))
    return np.argsort(-(np.load(DATA / "q.npy") @ np.load(f).T), axis=1, kind="stable")[:, :60]


SIZES = (200, 400, 800, 1600)
NAMES = [f"{m}-{s}" for m in ("chars", "words", "phrases", "sentences") for s in SIZES] + ["words-400-80", "words-800-160", "sentences-400-80", "sentences-800-160", "paragraph"]
DENSE = [f"{m}-{s}" for m in ("chars", "sentences") for s in SIZES] + ["words-400", "words-400-80", "paragraph"]
if len(sys.argv) > 1:  # only fill the vector cache for these names
    for name in sys.argv[1:]:
        n, p = name.removesuffix("+lead"), name.endswith("+lead")
        dense(n, [c for c in chunks(n) if c[0] < len(docs)], p)
    sys.exit()

if __name__ == "__main__":
    tokens = [newmm(q) for q in questions]
    word_cuts = [set(np.cumsum([len(w) for w in u]).tolist()) | {0} for u in WORDS[:len(docs)]]
    say(f"{len(docs)} documents (mean {np.mean([len(t) for t in docs]):.0f} characters) + {len(wiki)} other texts, {len(questions)} questions, budget {BUDGET} characters")
    say("sentence length: median", int(np.median([len(s) for u in SENT[:len(docs)] for s in u])), "| pieces between spaces: median", int(np.median([len(s) for t in docs for s in phrases(t)])))
    S, V = {}, {}
    for name in NAMES:
        C = chunks(name); own = [c for c in C if c[0] < len(docs)]
        whole = np.mean([any(i == d and a <= s and e <= b for i, a, b in own if i == d) for d, s, e in gold])
        inner = [(i, a) for i, a, b in own if a > 0]
        broken = np.mean([a not in word_cuts[i] for i, a in inner])
        S[name] = judge(sparse(C, tokens), C)
        text = f"{name:18} chunks {len(C):6} own {len(own):4} mean {np.mean([b - a for _, a, b in own]):5.0f} | starts inside a word {broken:.3f} | answer kept whole {whole:.3f} | BM25 {S[name].mean():.3f} {bootstrap_interval(S[name]).round(3)}"
        if name in DENSE:
            V[name] = judge(dense(name, own), own); text += f" | e5 (own documents only) {V[name].mean():.3f}"
        say(text)
    say("\n== with the document's first sentence added to the index text")
    for name in ("sentences-200", "sentences-400", "sentences-800"):
        C = chunks(name); own = [c for c in C if c[0] < len(docs)]
        r = judge(sparse(C, tokens, True), C); say(name, "BM25", round(r.mean(), 3), "difference, p", [round(float(z), 4) for z in paired_test(S[name], r)])
        if (CACHE / f"e5-{name}-lead.npy").exists():
            r = judge(dense(name, own, True), own); say(name, "e5", round(r.mean(), 3), "difference, p", [round(float(z), 4) for z in paired_test(V[name], r)])
    say("\n== pairs: second minus first, p")
    for a, b in (("chars-400", "words-400"), ("chars-400", "sentences-400"), ("words-400", "sentences-400"), ("words-400", "words-400-80"), ("sentences-400", "sentences-400-80"), ("chars-800", "sentences-800"), ("sentences-200", "sentences-800"), ("sentences-800", "paragraph"), ("sentences-400", "sentences-800"), ("sentences-800", "sentences-1600")):
        say(f"  {a} -> {b}: BM25", [round(float(z), 4) for z in paired_test(S[a], S[b])], "e5", [round(float(z), 4) for z in paired_test(V[a], V[b])] if a in V and b in V else "-")
    (HERE / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
