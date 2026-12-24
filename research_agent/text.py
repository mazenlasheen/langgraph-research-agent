"""Small text helpers shared by document search and the rule-based brain."""

import math
import re
from collections import Counter

STOPWORDS = set(
    """a about above all also am an and any are as at be been between both but by can could
    did do does each explain describe compare find for from get give had has have how i if in
    into is it its itself list me mean more most much my of on or our out please should show so
    some such tell than that the their them then there these they this those to up us use used
    using was way we were what when where which who why will with work works would you your
    difference different overview vs versus""".split()
)


def stem(word: str) -> str:
    """Crude suffix stripping, so 'integrates' and 'integration' match."""
    for suffix in ("ations", "ation", "ating", "ated", "ates", "ate", "ings", "ing", "ies", "es", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    if word.endswith("s") and len(word) == 4 and not word.endswith("ss"):
        return word[:-1]
    return word[:-1] if word.endswith("e") and len(word) > 4 else word


def keywords(text: str) -> list[str]:
    """Lower-cased content words, without repeats."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return list(dict.fromkeys(w for w in words if w not in STOPWORDS))


def terms(text: str) -> list[str]:
    """Lower-cased, stemmed content words, for matching."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [stem(w) for w in words if w not in STOPWORDS]


def coverage(query: str, passage: str) -> float:
    """Share of the query's content words that appear in the passage (0 to 1)."""
    wanted = set(terms(query))
    return len(wanted & set(terms(passage))) / len(wanted) if wanted else 0.0


def sentences(text: str) -> list[str]:
    # The second pattern handles extracts that lost the space between two paragraphs.
    parts = re.split(r"(?<=[.!?])\s+|(?<=[a-z][.!?])(?=[A-Z])", " ".join(text.split()))
    return [p for p in parts if len(p) > 20]


class BM25:
    """Okapi BM25 ranking. Enough for a small local corpus, with no extra service."""

    def __init__(self, passages: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.counts = [Counter(terms(p)) for p in passages]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg_length = sum(self.lengths) / max(len(self.lengths), 1) or 1
        self.doc_freq = Counter(t for c in self.counts for t in c)

    def rank(self, query: str) -> list[tuple[int, float]]:
        """(passage index, score) pairs, best first, leaving out passages with no match."""
        scores = []
        for i, counts in enumerate(self.counts):
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length)
            score = 0.0
            for term in set(terms(query)) & counts.keys():
                df = self.doc_freq[term]
                idf = math.log(1 + (len(self.counts) - df + 0.5) / (df + 0.5))
                score += idf * counts[term] * (self.k1 + 1) / (counts[term] + norm)
            if score:
                scores.append((i, score))
        return sorted(scores, key=lambda pair: -pair[1])
