"""python test_segment.py"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from segment import Segmenter, scores, spans

# Words are whole spans, and spaces are not words.
assert spans("ab cd", {0, 1, 3}) == {(0, 1), (1, 2), (3, 5)}
# One missed boundary: 5 of 6 characters right, but 1 of 3 words.
accuracy, precision, recall, f1 = scores([("abcdef", {0, 2, 4})], [{0, 2}])
assert (round(accuracy, 3), precision, round(recall, 3), f1) == (0.833, 0.5, 0.333, 0.4)

# The two readers give the same states as one bidirectional LSTM on packed input.
torch.manual_seed(0)
model = Segmenter("abcdef", hidden=8, embedding=4).eval()
both = nn.LSTM(4, 8, batch_first=True, bidirectional=True)
with torch.no_grad():
    for name, p in model.left.named_parameters():
        getattr(both, name).copy_(p)
    for name, p in model.right.named_parameters():
        getattr(both, name + "_reverse").copy_(p)
    texts = ["abcdef", "fa", "cab"]
    x = model.embed(pad_sequence([torch.tensor([model.ids[c] for c in t]) for t in texts], batch_first=True))
    lengths = torch.tensor([6, 2, 3])
    states = pad_packed_sequence(both(pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False))[0], batch_first=True)[0]
    expected, got = model.out(states).squeeze(-1), model(texts)[0]
for i, n in enumerate(lengths):
    assert torch.allclose(expected[i, :n], got[i, :n], atol=1e-6)
print("ok")
