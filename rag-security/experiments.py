"""Numbers for /blog/rag-security: filter by permission before or after the search. See README.md."""
import json, sys
from pathlib import Path

import numpy as np

from secure_search import search_for_user

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data_cache" / "thai-rag"
sys.stdout.reconfigure(encoding="utf-8")
lines, K, REPEATS = [], 5, 50


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)


gold, row = [], 0
for art in json.loads((DATA / "xquad.th.json").read_text(encoding="utf-8"))["data"]:
    for p in art["paragraphs"]:
        gold += [row] * len(p["qas"]); row += 1
gold = np.array(gold)
V = np.vstack([np.load(DATA / "p.npy"), np.load(DATA / "wiki.npy")])
Q = np.load(DATA / "q.npy")
assert len(gold) == len(Q) and row == len(np.load(DATA / "p.npy"))
scores = Q @ V.T
order = np.argsort(-scores, axis=1, kind="stable")
say(f"{len(V)} texts, {len(Q)} questions, k={K}, {REPEATS} random permission assignments per row; only questions whose answer the user may read")
for share in (0.5, 0.2, 0.1, 0.05):
    got = {n: [] for n in ("leak_any", "leak_share", "none", "post5", "empty5", "post50", "pre", "asked")}
    for seed in range(REPEATS):
        rng = np.random.default_rng(seed)
        may = rng.random(len(V)) < share
        ask = np.flatnonzero(may[gold]); o, g = order[ask], gold[ask][:, None]
        ok = may[o]; hit = o == g
        place = np.cumsum(ok, axis=1)  # position among readable texts
        got["asked"].append(len(ask))
        got["leak_any"].append((~ok[:, :K]).any(1).mean()); got["leak_share"].append((~ok[:, :K]).mean())
        got["none"].append(hit[:, :K].any(1).mean())
        got["post5"].append((hit & ok)[:, :K].any(1).mean()); got["empty5"].append((~ok[:, :K]).all(1).mean())
        got["post50"].append((hit & ok & (place <= K))[:, :50].any(1).mean())
        got["pre"].append((hit & ok & (place <= K)).any(1).mean())
        if seed == 0:  # the published function gives the same rows
            readers = [{"a"} if m else {"b"} for m in may]
            for i in range(0, len(ask), 25):
                assert (search_for_user(Q[ask[i]], V, readers, {"a"}, K) == o[i][ok[i]][:K]).all()
    m = {n: np.mean(v) for n, v in got.items()}
    say(f"user may read {share:4.0%} | questions {m['asked']:5.0f} | no filter: any forbidden text in top {K} {m['leak_any']:.3f}, share {m['leak_share']:.3f}, recall {m['none']:.3f} | "
        f"filter after top {K}: recall {m['post5']:.3f}, nothing but forbidden texts {m['empty5']:.3f} | after top 50: recall {m['post50']:.3f} | filter first: recall {m['pre']:.3f}")
    say("    readable texts left when filtering after top 5: mean", round(K * (1 - m["leak_share"]), 2))
(HERE / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
