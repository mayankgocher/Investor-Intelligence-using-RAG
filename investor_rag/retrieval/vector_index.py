"""Qdrant (local mode) with hybrid search: dense bge-small + BM25, merged with RRF.

Local mode stores everything in a folder (data/qdrant) with no server. It allows only one
process at a time, so don't run the ingestion script while the web app is running.
Searches are always filtered by company and fiscal year.
"""

import uuid
from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode, SparseEmbeddings
from qdrant_client import QdrantClient, models

from investor_rag.config import get_settings

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "sparse"


def report_filter(company: str, fiscal_year: str) -> models.Filter:
    return models.Filter(must=[
        models.FieldCondition(key="metadata.company", match=models.MatchValue(value=company)),
        models.FieldCondition(key="metadata.fiscal_year", match=models.MatchValue(value=fiscal_year)),
    ])


class VectorIndex:
    def __init__(self, dense: Embeddings, sparse: SparseEmbeddings,
                 client: QdrantClient | None = None, collection_name: str | None = None):
        s = get_settings()
        self.collection_name = collection_name or s.collection_name
        if client is None:
            s.qdrant_path.mkdir(parents=True, exist_ok=True)
            client = QdrantClient(path=str(s.qdrant_path))
        self.client = client
        self._ensure_collection(dense)
        self.store = QdrantVectorStore(
            client=self.client,
            collection_name=self.collection_name,
            embedding=dense,
            sparse_embedding=sparse,
            retrieval_mode=RetrievalMode.HYBRID,
            vector_name=DENSE_VECTOR,
            sparse_vector_name=SPARSE_VECTOR,
        )

    def _ensure_collection(self, dense: Embeddings) -> None:
        if self.client.collection_exists(self.collection_name):
            return
        size = len(dense.embed_query("dimension probe"))
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={DENSE_VECTOR: models.VectorParams(size=size, distance=models.Distance.COSINE)},
            # BM25 needs Qdrant to apply IDF at query time.
            sparse_vectors_config={SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )

    def delete_report(self, company: str, fiscal_year: str) -> None:
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(filter=report_filter(company, fiscal_year)),
        )

    def add_chunks(self, chunks: Sequence[Document], batch_size: int = 64) -> None:
        """Index chunks. IDs are derived from chunk_id, so re-ingesting replaces, never duplicates."""
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, c.metadata["chunk_id"])) for c in chunks]
        for i in range(0, len(chunks), batch_size):
            self.store.add_documents(list(chunks[i:i + batch_size]), ids=ids[i:i + batch_size])

    def search(self, query: str, company: str, fiscal_year: str, k: int) -> list[Document]:
        """Hybrid search (dense + BM25, RRF), restricted to one report."""
        results = self.store.similarity_search_with_score(
            query, k=k, filter=report_filter(company, fiscal_year),
            hybrid_fusion=models.FusionQuery(fusion=models.Fusion.RRF),
        )
        docs = []
        for doc, score in results:
            doc.metadata["hybrid_score"] = float(score)
            docs.append(doc)
        return docs

    def count(self, company: str, fiscal_year: str) -> int:
        return self.client.count(self.collection_name, count_filter=report_filter(company, fiscal_year)).count
