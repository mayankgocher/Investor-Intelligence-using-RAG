from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from qdrant_client import QdrantClient

from fakes import HashingDense, HashingSparse
from investor_rag.chat import NOT_FOUND, ChatService
from investor_rag.retrieval.reranker import Reranker
from investor_rag.retrieval.retriever import ReportRetriever
from investor_rag.retrieval.vector_index import VectorIndex


def chunk(company, page, text, i=0):
    return Document(page_content=text, metadata={
        "company": company, "fiscal_year": "FY2026", "page_number": page, "chunk_id": f"{company}_FY2026_p{page:04d}_c{i:02d}",
        "section": "fin_consolidated", "statement": "profit_and_loss", "basis": "consolidated", "entity": [company],
        "source": f"{company}_FY2026.pdf"})


def make_index():
    index = VectorIndex(HashingDense(), HashingSparse(), client=QdrantClient(":memory:"), collection_name="test")
    index.add_chunks([
        chunk("RELIANCE", 101, "Revenue from operations 10,75,675 total income 11,04,637"),
        chunk("RELIANCE", 6, "Credit rating: S&P raised the rating to A- in December 2025"),
        chunk("INFY", 287, "Revenue from operations 1,78,650 total income 1,82,972"),
    ])
    return index


def test_search_is_filtered_by_company_and_reingest_replaces():
    index = make_index()
    docs = index.search("revenue from operations", "INFY", "FY2026", k=5)
    assert {d.metadata["company"] for d in docs} == {"INFY"}
    index.add_chunks([chunk("INFY", 287, "Revenue from operations 1,78,650 total income 1,82,972")])
    assert index.count("INFY", "FY2026") == 1
    index.delete_report("INFY", "FY2026")
    assert index.count("INFY", "FY2026") == 0 and index.count("RELIANCE", "FY2026") == 2


def test_reranker_reorders_and_cuts_to_top_k():
    index = make_index()
    by_length = Reranker(scorer=lambda q, texts: [float(len(t)) for t in texts])
    docs = ReportRetriever(index, by_length, candidates=5, top_k=1).retrieve("rating", "RELIANCE", "FY2026")
    assert len(docs) == 1 and "rerank_score" in docs[0].metadata


def test_chat_rewrites_follow_ups_and_returns_sources():
    retriever = ReportRetriever(make_index(), None, candidates=5, top_k=2)
    llm = FakeListChatModel(responses=[
        "Revenue from operations was ₹10,75,675 crore [p101].",           # answer 1
        "What was Reliance's total income in FY2025-26?",                 # rewrite of follow-up
        "Total income was ₹11,04,637 crore [p101].",                       # answer 2
    ])
    chat = ChatService(retriever, llm=llm)
    first = chat.ask("s1", "What was revenue?", "RELIANCE", "Reliance Industries Limited", "FY2026")
    assert first.search_query == "What was revenue?"
    assert first.sources and all(s["source"] == "RELIANCE_FY2026.pdf" for s in first.sources)
    second = chat.ask("s1", "and total income?", "RELIANCE", "Reliance Industries Limited", "FY2026")
    assert second.search_query == "What was Reliance's total income in FY2025-26?"
    assert "11,04,637" in second.answer


def test_chat_with_no_chunks_says_not_found():
    class Empty:
        def retrieve(self, *a):
            return []
    chat = ChatService(Empty(), llm=FakeListChatModel(responses=["unused"]))
    assert chat.ask("s", "anything?", "X", "X Ltd", "FY2026").answer == NOT_FOUND
