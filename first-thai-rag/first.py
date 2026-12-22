"""Index 240 Thai passages, ask 1,190 questions, and measure how often the right passage is found."""
import json
import sys

from rag import Embedder, make_prompt, mrr, rank_of, recall_at, search

data_file, model_folder = sys.argv[1:3]

passages, questions, expected = [], [], []
with open(data_file, encoding="utf-8") as f:
    for article in json.load(f)["data"]:
        for paragraph in article["paragraphs"]:
            passages.append(paragraph["context"])
            for qa in paragraph["qas"]:
                questions.append(qa["question"])
                expected.append(len(passages) - 1)

embedder = Embedder(model_folder)
passage_vectors = embedder.encode(passages, "passage: ")
question_vectors = embedder.encode(questions, "query: ")

found = search(question_vectors, passage_vectors, k=10)
ranks = [rank_of(e, f) for e, f in zip(expected, found)]
print(len(passages), "passages,", len(questions), "questions")
for k in (1, 3, 5, 10):
    print(f"recall@{k}: {recall_at(ranks, k):.3f}")
print(f"MRR@10: {mrr(ranks):.3f}")

print(make_prompt(questions[0], [passages[i] for i in found[0, :3]]))
