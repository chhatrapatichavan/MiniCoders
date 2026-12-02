"""Frequency-based bigram and trigram language models."""

from collections import Counter, defaultdict
from typing import DefaultDict

from preprocessing import tokenize


class NgramLanguageModel:
    """Predict next words from observed corpus n-gram frequencies."""

    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tuple(tokens)
        self.bigram_counts: DefaultDict[str, Counter[str]] = defaultdict(Counter)
        self.trigram_counts: DefaultDict[tuple[str, str], Counter[str]] = defaultdict(Counter)

        for index in range(len(self.tokens) - 1):
            self.bigram_counts[self.tokens[index]][self.tokens[index + 1]] += 1

        for index in range(len(self.tokens) - 2):
            context = (self.tokens[index], self.tokens[index + 1])
            self.trigram_counts[context][self.tokens[index + 2]] += 1

    @property
    def statistics(self) -> dict[str, int]:
        """Return corpus statistics based on the loaded token sequence."""
        return {
            "tokens": len(self.tokens),
            "unique_words": len(set(self.tokens)),
            "bigrams": sum(sum(following.values()) for following in self.bigram_counts.values()),
            "trigrams": sum(sum(following.values()) for following in self.trigram_counts.values()),
        }

    def predict_next_words(self, sentence: str, top_k: int = 5) -> list[str]:
        """Return frequency-ranked next words using trigram then bigram context."""
        if top_k <= 0:
            return []

        context = tokenize(sentence)
        if not context:
            return []

        candidates: Counter[str] = Counter()
        if len(context) >= 2:
            candidates = self.trigram_counts.get((context[-2], context[-1]), Counter())

        if not candidates:
            candidates = self.bigram_counts.get(context[-1], Counter())

        return [word for word, _count in candidates.most_common(top_k)]
