"""Offline stand-ins for the real models, so tests run without downloads or API keys."""

import hashlib
import math
import re

from langchain_core.embeddings import Embeddings
from langchain_qdrant import SparseEmbeddings, SparseVector

_WORD = re.compile(r"[a-z]+|\d[\d,]*")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _h(token: str, mod: int) -> int:
    return int(hashlib.md5(token.encode()).hexdigest(), 16) % mod


class HashingDense(Embeddings):
    """Bag-of-words hashed into a fixed-size, L2-normalised vector."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for w in words(text):
            v[_h(w, self.dim)] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class HashingSparse(SparseEmbeddings):
    """Keyword vectors (hashed term counts). Qdrant applies IDF, giving BM25-like scoring."""

    def _embed(self, text: str) -> SparseVector:
        counts: dict[int, float] = {}
        for w in words(text):
            i = _h(w, 1 << 20)
            counts[i] = counts.get(i, 0.0) + 1.0
        idx = sorted(counts)
        return SparseVector(indices=idx, values=[1.0 + math.log(counts[i]) for i in idx])

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> SparseVector:
        return self._embed(text)


def word_count_tokens(text: str) -> int:
    """Rough token counter for tests: about 1.3 tokens per word-ish token."""
    return int(len(re.findall(r"\w+|[^\w\s]", text)) * 0.75) + 1
