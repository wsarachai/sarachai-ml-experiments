"""Thai word segmentation as a yes/no question per character: does a new word start here?"""
import random

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

torch.set_flush_denormal(True)


def read_conllu(path):
    """(text, starts) per sentence; starts holds the positions where a word of the treebank begins."""
    pairs = []
    for block in open(path, encoding="utf-8").read().strip().split("\n\n"):
        text, starts = "", set()
        for line in block.split("\n"):
            if not line.startswith("#"):
                columns = line.split("\t")
                starts.add(len(text))
                text += columns[1] + ("" if "SpaceAfter=No" in columns[9] else " ")
        pairs.append((text.rstrip(), starts))
    return pairs


def spans(text, starts):
    """Words as (start, end). A space always ends a word and is never a word itself."""
    words, begin = set(), None
    for i, c in enumerate(text + " "):
        if begin is not None and (c.isspace() or i in starts):
            words.add((begin, i))
            begin = None
        if begin is None and not c.isspace():
            begin = i
    return words


def scores(pairs, guesses):
    """Accuracy of the per-character answers, then precision, recall and F1 of whole words."""
    same = total = right = guessed = true = 0
    for (text, starts), guess in zip(pairs, guesses):
        a, b = spans(text, starts), spans(text, guess)
        first, second = {s for s, _ in a}, {s for s, _ in b}
        places = [i for i, c in enumerate(text) if not c.isspace()]
        same += sum((i in first) == (i in second) for i in places)
        total += len(places)
        right, guessed, true = right + len(a & b), guessed + len(b), true + len(a)
    return same / total, right / guessed, right / true, 2 * right / (guessed + true)


class Segmenter(nn.Module):
    def __init__(self, characters, hidden=128, embedding=64, both=True):
        super().__init__()
        self.ids = {c: i + 2 for i, c in enumerate(characters)}     # 0 is padding, 1 is an unseen character
        self.embed = nn.Embedding(len(characters) + 2, embedding, padding_idx=0)
        self.left = nn.LSTM(embedding, hidden, batch_first=True)                    # reads from the first character
        self.right = nn.LSTM(embedding, hidden, batch_first=True) if both else None  # reads from the last one
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(hidden * (2 if both else 1), 1)

    def forward(self, texts):
        rows = [torch.tensor([self.ids.get(c, 1) for c in t]) for t in texts]
        lengths = torch.tensor([len(r) for r in rows])
        x = self.drop(self.embed(pad_sequence(rows, batch_first=True)))
        states = self.left(x)[0]
        if self.right:
            place = torch.arange(x.shape[1])
            mirror = lengths[:, None] - 1 - place
            mirror = torch.where(mirror >= 0, mirror, place)[..., None]            # padding stays at the end
            flip = lambda v: v.gather(1, mirror.expand(-1, -1, v.shape[2]))
            states = torch.cat([states, flip(self.right(flip(x))[0])], dim=2)
        return self.out(self.drop(states)).squeeze(-1), lengths      # one number per character

    @torch.no_grad()
    def cut(self, texts, size=64):
        self.eval()
        starts = []
        for i in range(0, len(texts), size):
            logits, lengths = self(texts[i:i + size])
            starts += [set((row[:n] > 0).nonzero().flatten().tolist()) for row, n in zip(logits, lengths)]
        return starts


def fit(model, train, dev, epochs=30, patience=3, lr=3e-3, size=32):
    """Train until the word F1 of the dev set has not improved for `patience` epochs; keep the best weights."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = sorted(train, key=lambda p: len(p[0]) * random.uniform(0.8, 1.2))    # similar lengths together
        batches = [order[i:i + size] for i in range(0, len(order), size)]
        for batch in random.sample(batches, len(batches)):
            texts, starts = zip(*batch)
            logits, lengths = model(texts)
            target = pad_sequence([torch.tensor([float(j in s) for j in range(len(t))]) for t, s in zip(texts, starts)], batch_first=True)
            real = torch.arange(logits.shape[1])[None] < lengths[:, None]      # leave the padding out of the loss
            optimizer.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(logits[real], target[real]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        f1 = scores(dev, model.cut([t for t, _ in dev]))[3]
        if f1 > best:
            best, best_epoch = f1, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return best_epoch, best
