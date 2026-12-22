"""A minimal Thai retriever: embed passages, embed a question, return the nearest passages."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Padding, Tokenizer, Truncation


class Embedder:
    def __init__(self, folder, threads=8):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.model = ort.InferenceSession(str(Path(folder) / "model.onnx"), options,
                                          providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.model.get_inputs()}
        tokenizer = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
        tokenizer.truncation = Truncation(max_length=512)
        tokenizer.padding = Padding(pad_id=1, pad_token="<pad>")
        self.tokenizer = tokenizer.compile()

    def encode(self, texts, prefix, batch=16):
        texts = [prefix + t for t in texts]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together
        out = [None] * len(texts)
        for start in range(0, len(order), batch):
            rows = order[start:start + batch]
            tokens = self.tokenizer.encode_batch([texts[i] for i in rows])
            ids = np.array([t.ids for t in tokens], dtype=np.int64)
            mask = np.array([t.attention_mask for t in tokens], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            hidden = self.model.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
            mean = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            for i, v in zip(rows, mean / np.linalg.norm(mean, axis=1, keepdims=True)):
                out[i] = v
        return np.array(out, dtype=np.float32)


def search(question_vectors, passage_vectors, k):
    """Row numbers of the k most similar passages for every question, best first."""
    scores = question_vectors @ passage_vectors.T
    return np.argsort(-scores, axis=1, kind="stable")[:, :k]


def rank_of(expected, found):
    """1 for the first place, 0 when the expected passage was not found."""
    hit = np.nonzero(found == expected)[0]
    return int(hit[0]) + 1 if len(hit) else 0


def recall_at(ranks, k):
    ranks = np.asarray(ranks)
    return float(np.mean((ranks > 0) & (ranks <= k)))


def mrr(ranks, k=10):
    return float(np.mean([1 / r if 0 < r <= k else 0 for r in ranks]))


def make_prompt(question, passages):
    context = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    return (
        "ตอบคำถามโดยใช้เฉพาะข้อความอ้างอิงด้านล่าง และระบุหมายเลขข้อความที่ใช้ "
        "ถ้าข้อความอ้างอิงไม่มีคำตอบ ให้ตอบว่า \"ไม่พบในเอกสาร\"\n\n"
        f"ข้อความอ้างอิง:\n{context}\n\nคำถาม: {question}\nคำตอบ:"
    )
