import time

import torch
from pythainlp.tokenize import word_tokenize

from sentiment import LABELS, Batches, LSTMClassifier, evaluate, fit, load


def words(text):
    return word_tokenize(text, engine="newmm", keep_whitespace=False)


torch.manual_seed(0)
torch.set_num_threads(4)
train, valid, test = load("../data_cache/rnn-lstm/wisesight")
data = Batches(train, words, max_len=100, min_count=2)   # vocabulary from the training set only
train_x, valid_x, test_x = [data.encode(part) for part in (train, valid, test)]

model = LSTMClassifier(vocabulary=len(data.ids) + 2)
start = time.perf_counter()
epoch = fit(model, data.make, train_x, valid_x)
accuracy, f1 = evaluate(model, data.make(test_x, size=256))
print(f"best epoch {epoch}, {time.perf_counter() - start:.0f} s")
print(f"test accuracy {accuracy:.3f}, macro F1 {f1:.3f}")

examples = ["อาหารอร่อยมาก จะกลับไปอีก", "รอนานมาก พนักงานไม่สนใจเลย", "ร้านเปิดสิบโมงเช้าทุกวัน"]
x, lengths, _ = next(data.make(data.encode([(text, 0) for text in examples])))
for text, row in zip(examples, model(x, lengths).softmax(1)):
    print(f"{LABELS[row.argmax()]} {row.max():.2f}  {text}")
