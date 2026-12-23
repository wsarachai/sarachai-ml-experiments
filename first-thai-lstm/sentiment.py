"""Thai sentiment data (Wisesight) and an LSTM classifier that reads one token at a time."""
import random
from pathlib import Path

import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.nn.utils.rnn import pad_sequence

torch.set_flush_denormal(True)   # tiny gradients would otherwise slow the CPU down
LABELS = ["pos", "neu", "neg", "q"]


def load(folder, seed=0):
    """Return train, validation and test lists of (text, label): 80, 10 and 10 percent of every label."""
    parts = [[], [], []]
    rng = random.Random(seed)
    for label, name in enumerate(LABELS):
        lines = (Path(folder) / f"{name}.txt").read_text(encoding="utf-8").split("\n")
        rows = [(line.strip(), label) for line in lines if line.strip()]
        rng.shuffle(rows)
        a, b = int(len(rows) * 0.8), int(len(rows) * 0.9)
        for part, piece in zip(parts, (rows[:a], rows[a:b], rows[b:])):
            part += piece
    return parts


class Batches:
    """Turn texts into padded tensors. Id 0 is padding, id 1 is a token never seen in training."""

    def __init__(self, train, tokenize=list, max_len=200, min_count=1):
        counts = {}
        for text, _ in train:
            for token in tokenize(text):
                counts[token] = counts.get(token, 0) + 1
        self.ids = {t: i for i, t in enumerate(sorted(t for t in counts if counts[t] >= min_count), 2)}
        self.tokenize, self.max_len = tokenize, max_len

    def encode(self, rows):
        return [(torch.tensor([self.ids.get(t, 1) for t in self.tokenize(text)[:self.max_len]]), label)
                for text, label in rows]

    @staticmethod
    def make(encoded, size=64, shuffle=False):
        order = torch.randperm(len(encoded)).tolist() if shuffle else range(len(encoded))
        for start in range(0, len(encoded), size):
            rows = [encoded[i] for i in order[start:start + size]]
            lengths = torch.tensor([len(x) for x, _ in rows])
            yield pad_sequence([x for x, _ in rows], batch_first=True), lengths, torch.tensor([y for _, y in rows])


class LSTMClassifier(nn.Module):
    def __init__(self, vocabulary, embedding=64, hidden=128, classes=len(LABELS)):
        super().__init__()
        self.embed = nn.Embedding(vocabulary, embedding, padding_idx=0)
        self.lstm = nn.LSTM(embedding, hidden, batch_first=True)
        self.out = nn.Linear(hidden, classes)

    def forward(self, x, lengths):
        states, _ = self.lstm(self.embed(x))                       # one state per token
        last = states[torch.arange(len(x)), lengths - 1]           # the state after the last real token
        return self.out(last)


def evaluate(model, batches):
    model.eval()
    guess, truth = [], []
    with torch.no_grad():
        for x, lengths, y in batches:
            guess += model(x, lengths).argmax(1).tolist()
            truth += y.tolist()
    accuracy = sum(g == t for g, t in zip(guess, truth)) / len(truth)
    return accuracy, f1_score(truth, guess, average="macro")


def fit(model, make, train, valid, epochs=10, patience=2, lr=2e-3):
    """Train until validation macro F1 has not improved for `patience` epochs; keep the best weights."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for x, lengths, y in make(train, shuffle=True):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x, lengths), y).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        _, f1 = evaluate(model, make(valid, size=256))
        if f1 > best:
            best, best_epoch = f1, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return best_epoch
