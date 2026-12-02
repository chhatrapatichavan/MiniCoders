"""Text normalization and NLTK Gutenberg corpus loading."""

import re

import nltk
from nltk.tokenize import RegexpTokenizer

TOKENIZER = RegexpTokenizer(r"[a-z]+(?:'[a-z]+)?")
CORPUS_FILE = "austen-emma.txt"


class CorpusError(RuntimeError):
    """Raised when the required Gutenberg corpus cannot be loaded."""


def tokenize(text: str) -> list[str]:
    """Lowercase text and return word tokens without surrounding punctuation."""
    normalized = re.sub(r"[^a-z']+", " ", text.lower())
    return TOKENIZER.tokenize(normalized)


def load_emma_tokens() -> list[str]:
    """Load and preprocess Jane Austen's Emma from the NLTK Gutenberg corpus."""
    resource_paths = ("corpora/gutenberg", "corpora/gutenberg.zip")
    if not any(_resource_exists(path) for path in resource_paths):
        try:
            downloaded = nltk.download("gutenberg", quiet=True)
        except OSError as error:
            raise CorpusError("Could not download the NLTK Gutenberg corpus.") from error
        if not downloaded:
            raise CorpusError(
                "The NLTK Gutenberg corpus is unavailable. Check your internet connection "
                "and try again."
            )

    try:
        from nltk.corpus import gutenberg

        return tokenize(gutenberg.raw(CORPUS_FILE))
    except (LookupError, OSError) as error:
        raise CorpusError(
            "Could not read austen-emma.txt from the NLTK Gutenberg corpus. "
            "Please check that the corpus downloaded successfully."
        ) from error


def _resource_exists(path: str) -> bool:
    try:
        nltk.data.find(path)
        return True
    except LookupError:
        return False