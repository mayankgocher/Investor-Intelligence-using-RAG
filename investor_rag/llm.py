"""Groq chat model (via LangChain)."""

from functools import lru_cache

from langchain_groq import ChatGroq

from investor_rag.config import get_settings


@lru_cache
def chat_model(temperature: float = 0.0) -> ChatGroq:
    s = get_settings()
    if not s.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    return ChatGroq(model=s.groq_model, api_key=s.groq_api_key, temperature=temperature,
                    max_retries=2)


def format_chunks(chunks) -> str:
    """Render retrieved chunks with their metadata for a prompt."""
    blocks = []
    for c in chunks:
        m = c.metadata
        heading = next((m[f"heading_level_{i}"] for i in range(6, 0, -1) if m.get(f"heading_level_{i}")), "")
        entity = ", ".join(m.get("entity") or [])
        blocks.append(
            f"[chunk_id: {m.get('chunk_id')}]\n"
            f"page: {m.get('page_number')} | section: {m.get('section')} | statement: {m.get('statement')} | "
            f"basis: {m.get('basis')} | entity: {entity} | heading: {heading}\n"
            f"{c.page_content}"
        )
    return "\n\n---\n\n".join(blocks)
