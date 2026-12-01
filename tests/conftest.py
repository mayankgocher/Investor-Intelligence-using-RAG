import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from fakes import word_count_tokens  # noqa: E402
from investor_rag.ingestion import tokens  # noqa: E402


@pytest.fixture(autouse=True)
def offline_tokenizer():
    """Tests never download the real tokenizer."""
    tokens.set_token_counter(word_count_tokens)
    yield
    tokens.set_token_counter(None)
