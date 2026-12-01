"""Token counting with the embedding model's own tokenizer (bge-small).

Characters are a poor stand-in for tokens in these reports (2.4 to 5.8 characters per token),
and number-heavy tables are exactly where a character count underestimates. So every size
decision in chunking uses real token counts. The tokenizer is loaded once, on first use.
"""

from collections.abc import Callable
from functools import lru_cache

from investor_rag.config import get_settings

_override: Callable[[str], int] | None = None


@lru_cache
def _tokenizer():
    from tokenizers import Tokenizer

    return Tokenizer.from_pretrained(get_settings().tokenizer_model)


def count_tokens(text: str) -> int:
    """Number of bge-small tokens in `text` (without special tokens)."""
    if _override is not None:
        return _override(text)
    return len(_tokenizer().encode(text, add_special_tokens=False).ids)


def set_token_counter(counter: Callable[[str], int] | None) -> None:
    """Replace the tokenizer (used by tests that must run offline). Pass None to reset."""
    global _override
    _override = counter
