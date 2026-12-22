"""Compare two versions of a retriever on the same questions. Input: a list of {id, type, before, after} ranks."""
import json
import sys

from metrics import bootstrap_interval, paired_test, recall, reciprocal_rank

K = 6
with open(sys.argv[1], encoding="utf-8") as f:
    rows = json.load(f)


def show(label, ranks):
    low, high = bootstrap_interval(recall(ranks, K))
    print(f"{label:16} n={len(ranks):3}  recall@1 {recall(ranks, 1).mean():.3f}  "
          f"recall@{K} {recall(ranks, K).mean():.3f} [{low:.3f}, {high:.3f}]  "
          f"MRR@{K} {reciprocal_rank(ranks, K).mean():.3f}")


before = [r["before"] or 0 for r in rows]
after = [r["after"] or 0 for r in rows]
show("before", before)
show("after", after)
for kind in dict.fromkeys(r["type"] for r in rows):
    show(f"after, {kind}", [r["after"] or 0 for r in rows if r["type"] == kind])

a, b = recall(before, K), recall(after, K)
difference, p = paired_test(a, b)
print(f"gained {int((b > a).sum())}, lost {int((b < a).sum())}, difference {difference:+.3f}, p = {p:.2f}")
print("still missing:", [r["id"] for r in rows if not r["after"]])
