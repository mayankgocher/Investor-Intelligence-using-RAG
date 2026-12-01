"""Chat over one report: follow-up rewriting, retrieval, cited answers.

- The first question in a session is searched as typed.
- Later questions are rewritten into a standalone question using the last few turns.
- Company and year always come from the UI (search filters); the rewrite never changes them.
- Answers use only the retrieved chunks, cite pages as [p101], and say so when not found.
"""

from collections import defaultdict, deque
from dataclasses import dataclass, field

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from investor_rag.config import get_settings
from investor_rag.llm import format_chunks
from investor_rag.retrieval.retriever import ReportRetriever

NOT_FOUND = "I couldn't find this in the report."

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the user's follow-up question as a standalone question about the same annual "
               "report, using the conversation for context. Keep it short. If it is already standalone, "
               "return it unchanged. Return only the question."),
    ("human", "Conversation:\n{history}\n\nFollow-up question: {question}"),
])

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You answer questions about the {fy_label} annual report of {company_name}, using ONLY the excerpts below.

Rules:
1. Use only the excerpts. No outside knowledge, even if you know the answer.
2. Cite the page of every fact inline, like [p101].
3. Copy numbers exactly as printed, with their units. Do not round or convert unless asked.
4. Default to the consolidated figures of {company_name} for {fy_label}. If you use a standalone figure or a
   subsidiary's figure (see each excerpt's basis and entity), say so explicitly.
5. If the excerpts do not contain the answer, reply exactly: "{not_found}"
6. Be concise."""),
    ("human", "Excerpts:\n{context}\n\nQuestion: {question}"),
])


@dataclass
class ChatAnswer:
    answer: str
    question: str
    search_query: str
    sources: list[dict] = field(default_factory=list)


class ChatService:
    def __init__(self, retriever: ReportRetriever, llm=None):
        self.retriever = retriever
        self._llm = llm
        self._history: dict[str, deque] = defaultdict(lambda: deque(maxlen=get_settings().chat_history_turns))

    @property
    def llm(self):
        if self._llm is None:
            from investor_rag.llm import chat_model
            self._llm = chat_model()
        return self._llm

    def _rewrite(self, session_id: str, question: str) -> str:
        history = self._history.get(session_id)
        if not history:
            return question
        text = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in history)
        rewritten = (REWRITE_PROMPT | self.llm | StrOutputParser()).invoke({"history": text, "question": question})
        return rewritten.strip() or question

    def ask(self, session_id: str, question: str, company: str, company_name: str,
            fiscal_year: str) -> ChatAnswer:
        key = f"{session_id}:{company}:{fiscal_year}"   # history is per report
        search_query = self._rewrite(key, question)
        chunks = self.retriever.retrieve(search_query, company, fiscal_year)
        if not chunks:
            answer = NOT_FOUND
        else:
            end = int(fiscal_year[2:])
            answer = (ANSWER_PROMPT | self.llm | StrOutputParser()).invoke({
                "fy_label": f"FY{end - 1}-{str(end)[-2:]}", "company_name": company_name,
                "not_found": NOT_FOUND, "context": format_chunks(chunks), "question": search_query,
            }).strip()
        self._history[key].append((question, answer))
        sources = [{
            "page_number": c.metadata.get("page_number"),
            "section": c.metadata.get("section"),
            "statement": c.metadata.get("statement"),
            "basis": c.metadata.get("basis"),
            "entity": c.metadata.get("entity"),
            "chunk_id": c.metadata.get("chunk_id"),
            "source": c.metadata.get("source"),
        } for c in chunks]
        return ChatAnswer(answer=answer, question=question, search_query=search_query, sources=sources)

    def reset(self, session_id: str) -> None:
        for key in [k for k in self._history if k.startswith(f"{session_id}:")]:
            del self._history[key]
