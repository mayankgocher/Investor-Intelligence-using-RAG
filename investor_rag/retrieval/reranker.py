"""Cross-encoder reranker (ms-marco-MiniLM-L-6-v2 via FastEmbed, CPU).

It reads the question and each candidate chunk together and rescores them. It only sees chunk
text, not metadata, so it does not separate standalone/consolidated/subsidiary lookalikes:
that stays the LLM's job, using the metadata.
"""

from collections.abc import Callable, Sequence
from functools import lru_cache

from langchain_core.documents import Document

from investor_rag.config import get_settings

Scorer = Callable[[str, list[str]], list[float]]


class Reranker:
    def __init__(self, scorer: Scorer | None = None, model_name: str | None = None):
        if scorer is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            s = get_settings()
            model = TextCrossEncoder(model_name=model_name or s.rerank_model,
                                     cache_dir=str(s.models_dir), local_files_only=True)
            scorer = lambda query, texts: list(model.rerank(query, texts))  # noqa: E731
        self._score = scorer

    def rerank(self, query: str, docs: Sequence[Document], top_k: int) -> list[Document]:
        if not docs:
            return []
        scores = self._score(query, [d.page_content for d in docs])
        ranked = sorted(zip(docs, scores), key=lambda pair: pair[1], reverse=True)
        out = []
        for doc, score in ranked[:top_k]:
            doc.metadata["rerank_score"] = float(score)
            out.append(doc)
        return out


@lru_cache
def default_reranker() -> Reranker:
    return Reranker()
