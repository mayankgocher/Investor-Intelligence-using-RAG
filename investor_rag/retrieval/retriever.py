"""Retrieval pipeline: hybrid search (20 candidates) -> reranker -> top 5, for one report."""

from langchain_core.documents import Document

from investor_rag.config import get_settings
from investor_rag.retrieval.reranker import Reranker
from investor_rag.retrieval.vector_index import VectorIndex


class ReportRetriever:
    def __init__(self, index: VectorIndex, reranker: Reranker | None,
                 candidates: int | None = None, top_k: int | None = None):
        s = get_settings()
        self.index = index
        self.reranker = reranker
        self.candidates = candidates or s.retrieve_candidates
        self.top_k = top_k or s.top_k

    def retrieve(self, query: str, company: str, fiscal_year: str) -> list[Document]:
        candidates = self.index.search(query, company, fiscal_year, k=self.candidates)
        if self.reranker is None:
            return candidates[: self.top_k]
        return self.reranker.rerank(query, candidates, top_k=self.top_k)
