"""Train one segmenter and cut a few made-up sentences.  python demo.py <folder with tud-train/dev/test.conllu>"""
import random
import sys

import torch

from segment import Segmenter, fit, read_conllu, scores, spans

random.seed(0)
torch.manual_seed(0)
train, dev, test = (read_conllu(f"{sys.argv[1]}/tud-{part}.conllu") for part in ("train", "dev", "test"))
model = Segmenter(sorted({c for text, _ in train for c in text}))
epoch, best = fit(model, train, dev)
print(f"best epoch {epoch}, dev word F1 {best:.3f}")
print("test: characters %.3f, precision %.3f, recall %.3f, F1 %.3f" % scores(test, model.cut([t for t, _ in test])))
for text in ["นักวิจัยตัดคำภาษาไทยด้วยคอมพิวเตอร์", "เด็กนั่งตากลมที่ริมทะเล", "เด็กคนนี้มีตากลมโต"]:
    print("|".join(text[a:b] for a, b in sorted(spans(text, model.cut([text])[0]))))
