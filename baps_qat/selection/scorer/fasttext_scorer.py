"""PreSelect-compatible fastText scorer interface with a pure-Python fallback."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from baps_qat.core.base import Scorer
from baps_qat.core.registry import SCORER_REGISTRY

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


@SCORER_REGISTRY.register("fasttext")
class FastTextScorer(Scorer):
    """A small text classifier exposing the scorer API expected by selectors.

    The class keeps the public shape of a fastText scorer, but uses a streaming
    multinomial log-odds model by default so tests and tiny experiments do not
    require the external ``fasttext`` binary.
    """

    def __init__(
        self,
        epochs: int = 5,
        lr: float = 0.1,
        word_ngrams: int = 1,
        lowercase: bool = True,
        model_path: str | None = None,
        **kw: Any,
    ):
        """Initialize the scorer."""
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.word_ngrams = int(word_ngrams)
        self.lowercase = bool(lowercase)
        self.extra_kwargs = dict(kw)
        self.pos_counts: Counter[str] = Counter()
        self.neg_counts: Counter[str] = Counter()
        self.pos_docs = 0
        self.neg_docs = 0
        self.vocab: set[str] = set()
        if model_path is not None:
            self.load(model_path)

    def fit(self, texts: Iterable[str], labels: Iterable[int | float]) -> None:
        """Fit the scorer from text-label pairs."""
        for text, label in zip(texts, labels, strict=False):
            tokens = list(self._tokens(text))
            if float(label) >= 0.5:
                self.pos_docs += 1
                self.pos_counts.update(tokens)
            else:
                self.neg_docs += 1
                self.neg_counts.update(tokens)
            self.vocab.update(tokens)

    def score(self, docs: Iterable[str]) -> Iterator[float]:
        """Yield probabilities that documents belong to the positive class."""
        for doc in docs:
            yield self._score_one(doc)

    def save(self, path: str) -> None:
        """Save scorer state as JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "epochs": self.epochs,
            "lr": self.lr,
            "word_ngrams": self.word_ngrams,
            "lowercase": self.lowercase,
            "pos_counts": dict(self.pos_counts),
            "neg_counts": dict(self.neg_counts),
            "pos_docs": self.pos_docs,
            "neg_docs": self.neg_docs,
        }
        with target.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True)

    def load(self, path: str) -> None:
        """Load scorer state from JSON."""
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        self.epochs = int(payload.get("epochs", self.epochs))
        self.lr = float(payload.get("lr", self.lr))
        self.word_ngrams = int(payload.get("word_ngrams", self.word_ngrams))
        self.lowercase = bool(payload.get("lowercase", self.lowercase))
        self.pos_counts = Counter(payload.get("pos_counts", {}))
        self.neg_counts = Counter(payload.get("neg_counts", {}))
        self.pos_docs = int(payload.get("pos_docs", 0))
        self.neg_docs = int(payload.get("neg_docs", 0))
        self.vocab = set(self.pos_counts) | set(self.neg_counts)

    def _score_one(self, text: str) -> float:
        """Score one document with smoothed log odds."""
        vocab_size = max(1, len(self.vocab))
        pos_total = sum(self.pos_counts.values()) + vocab_size
        neg_total = sum(self.neg_counts.values()) + vocab_size
        prior = math.log((self.pos_docs + 1.0) / (self.neg_docs + 1.0))
        logit = prior
        tokens = list(self._tokens(text))
        if not tokens:
            return _sigmoid(logit)
        norm = math.sqrt(len(tokens))
        for token in tokens:
            p_pos = (self.pos_counts[token] + 1.0) / pos_total
            p_neg = (self.neg_counts[token] + 1.0) / neg_total
            logit += math.log(p_pos / p_neg) / norm
        return _sigmoid(logit)

    def _tokens(self, text: str) -> Iterator[str]:
        """Yield word and optional word-ngram tokens."""
        source = text.lower() if self.lowercase else text
        words = TOKEN_RE.findall(source)
        for word in words:
            yield word
        for ngram_size in range(2, self.word_ngrams + 1):
            for idx in range(0, max(0, len(words) - ngram_size + 1)):
                yield "_".join(words[idx : idx + ngram_size])


def _sigmoid(value: float) -> float:
    """Numerically stable sigmoid."""
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)

