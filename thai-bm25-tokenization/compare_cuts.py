"""Search 240 Thai passages with BM25 after cutting the text in three ways."""
import json
import sys

from bm25 import BM25
from pythainlp.tokenize import word_tokenize


def spaces(text):
    return text.lower().split()


def newmm(text):
    words = word_tokenize(text.lower(), engine="newmm", keep_whitespace=False)
    return [w.strip() for w in words if w.strip()]


def three_characters(text):
    return [part[i:i + 3] for part in text.lower().split() for i in range(max(1, len(part) - 2))]


passages, questions, expected = [], [], []
with open(sys.argv[1], encoding="utf-8") as f:
    for article in json.load(f)["data"]:
        for paragraph in article["paragraphs"]:
            passages.append(paragraph["context"].lstrip("\ufeff"))
            for qa in paragraph["qas"]:
                questions.append(qa["question"])
                expected.append(len(passages) - 1)

for name, cut_passage, cut_question in [
    ("spaces", spaces, spaces),
    ("newmm", newmm, newmm),
    ("3 characters", three_characters, three_characters),
    ("newmm / 3 characters", newmm, three_characters),
]:
    index = BM25([cut_passage(p) for p in passages])
    first = five = 0
    for question, answer in zip(questions, expected):
        found = [i for i, _ in index.search(cut_question(question), top=5)]
        first += found[:1] == [answer]
        five += answer in found
    print(f"{name:21} recall@1 {first / len(questions):.3f}  recall@5 {five / len(questions):.3f}")
