"""A small BM25 with an inverted index. Tokenizing is left to the caller."""
from collections import Counter, defaultdict
from math import log


class BM25:
    def __init__(self, documents, k=1.2, b=0.75):
        """documents: one list of tokens per document."""
        self.k, self.b, self.n = k, b, len(documents)
        lengths = [len(d) for d in documents]
        average = sum(lengths) / self.n
        self.norm = [1 - b + b * length / average for length in lengths]
        self.postings = defaultdict(list)
        for i, tokens in enumerate(documents):
            for term, tf in Counter(tokens).items():
                self.postings[term].append((i, tf))

    def search(self, query, top=10):
        """Return (document number, score) pairs, best first. query: a list of tokens."""
        scores = defaultdict(float)
        for term, repeat in Counter(query).items():
            found = self.postings.get(term, [])
            if found:
                idf = log(self.n / len(found))
                for i, tf in found:
                    scores[i] += repeat * idf * tf / (self.k * self.norm[i] + tf)
        return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:top]
