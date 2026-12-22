"""Cut a Thai text into chunks of at most `size` characters without breaking its units."""
import re

import openthai_nlp_core_lite as openthai
from pythainlp.tokenize import word_tokenize


def words(text):
    return word_tokenize(text, engine="newmm", keep_whitespace=True)


def phrases(text):
    """Pieces that end at a space or a line break."""
    return re.findall(r"\S+\s*|\s+", text)


def sentences(text):
    """Sentences found by OpenThai, as pieces that add up to the original text."""
    out, last = [], 0
    for s in openthai.sent_tokenize(text)[1:]:
        at = text.find(s, last)
        if at > last:
            out.append(text[last:at]); last = at
    return out + [text[last:]]


def pack(units, size, overlap=0):
    """Join consecutive units until the next one no longer fits. Return (start, end) positions.

    overlap: how many characters, in whole units, to repeat from the previous chunk.
    A single unit longer than size becomes a chunk of its own.
    """
    spans, start, end, cuts = [], 0, 0, [0]
    for unit in units:
        if end > start and end + len(unit) - start > size:
            spans.append((start, end))
            keep = max(end - overlap, end + len(unit) - size)
            start = min((c for c in cuts if keep <= c), default=end)
        end += len(unit)
        cuts.append(end)
    if end > start:
        spans.append((start, end))
    return spans
