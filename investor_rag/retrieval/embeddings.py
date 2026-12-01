"""Embedding models, both run locally on CPU through FastEmbed (ONNX).

- Dense: bge-small-en-v1.5 (384 dimensions), wrapped as a LangChain `Embeddings`.
- Sparse: BM25 via langchain-qdrant's `FastEmbedSparse`, stored in Qdrant next to the dense
  vectors so hybrid search needs no separate in-memory keyword index.
"""

from functools import lru_cache

from langchain_core.embeddings import Embeddings

from investor_rag.config import get_settings


class FastEmbedDense(Embeddings):
    """bge-small via FastEmbed. Queries use FastEmbed's query encoding."""

    def __init__(self, model_name: str | None = None, batch_size: int = 32):
        from fastembed import TextEmbedding

        self.model_name = model_name or get_settings().embedding_model
        self.batch_size = batch_size
        self._model = TextEmbedding(model_name=self.model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts, batch_size=self.batch_size)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


@lru_cache
def dense_embeddings() -> Embeddings:
    return FastEmbedDense()


@lru_cache
def sparse_embeddings():
    from langchain_qdrant import FastEmbedSparse

    return FastEmbedSparse(model_name=get_settings().sparse_model)
