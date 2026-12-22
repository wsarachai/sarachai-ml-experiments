"""The ways of cutting Thai text compared in the article. Each returns a list of lower-case tokens."""
import openthai_nlp_core_lite as openthai
from pythainlp.tokenize import word_tokenize


def spaces(text):
    return text.lower().split()


def newmm(text):
    return [w.strip() for w in word_tokenize(text.lower(), engine="newmm", keep_whitespace=False) if w.strip()]


def openthai_words(unit):
    return lambda text: [w.strip().lower() for w in openthai.tokenize(text, unit=unit) if w.strip()]


def characters(n):
    def cut(text):
        return [part[i:i + n] for part in text.lower().split() for i in range(max(1, len(part) - n + 1))]
    return cut
