"""Make sure every local model is in the project's model folder (`data/models/`) before use.

FastEmbed downloads a model's files several at a time, and some networks reset those parallel
connections. So models are fetched here instead, the way that works on such networks: one file
at a time, without Hugging Face's Xet transfer, retrying a few times. A model already in the
folder needs no network at all, and the loaders are then told to use local files only.

Models:
- bge-small (dense), BM25 (sparse) and the MiniLM reranker, which FastEmbed loads
- bge-small's tokenizer.json, used for token counts in chunking
"""

import logging
import time
from functools import lru_cache
from pathlib import Path

from investor_rag.config import get_settings

log = logging.getLogger(__name__)

ATTEMPTS = 6
WAIT_SECONDS = 5

# Files FastEmbed always asks for besides the model's own (see fastembed.common.model_management).
_FASTEMBED_COMMON = ["config.json", "tokenizer.json", "tokenizer_config.json",
                     "special_tokens_map.json", "preprocessor_config.json"]


def models_dir() -> Path:
    path = get_settings().models_dir
    path.mkdir(parents=True, exist_ok=True)
    return path


def _with_retries(what: str, fetch):
    """Run `fetch` up to ATTEMPTS times; network errors are retried after a short wait."""
    from huggingface_hub import constants

    constants.HF_HUB_DISABLE_XET = True  # plain HTTPS downloads, read by huggingface_hub per call
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return fetch()
        except Exception as err:  # connection resets surface as several different error types
            if attempt == ATTEMPTS:
                raise RuntimeError(
                    f"Could not download {what} after {ATTEMPTS} attempts ({err}). "
                    "The network may be blocking huggingface.co: try another network once, "
                    "then run the same command again.") from err
            log.warning("Download of %s failed (attempt %d/%d): %s", what, attempt, ATTEMPTS, err)
            time.sleep(WAIT_SECONDS)


def _fastembed_description(model_name: str):
    from fastembed import SparseTextEmbedding, TextEmbedding
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    for registry in (*TextEmbedding.EMBEDDINGS_REGISTRY, *SparseTextEmbedding.EMBEDDINGS_REGISTRY,
                     *TextCrossEncoder.CROSS_ENCODER_REGISTRY):
        try:
            return registry._get_model_description(model_name)
        except (ValueError, KeyError):
            continue
    raise ValueError(f"{model_name} is not a FastEmbed model")


def ensure_fastembed_model(model_name: str) -> None:
    """Download a FastEmbed model's Hugging Face files into models_dir(), unless already there."""
    from huggingface_hub import snapshot_download

    desc = _fastembed_description(model_name)
    repo = desc.sources.hf
    needed = [desc.model_file, *desc.additional_files]
    patterns = _FASTEMBED_COMMON + needed
    cache = str(models_dir())

    def cached() -> bool:
        try:
            path = Path(snapshot_download(repo, allow_patterns=patterns, cache_dir=cache,
                                          local_files_only=True))
        except Exception:
            return False
        return all((path / f).exists() for f in needed)

    if cached():
        return
    log.info("Downloading %s (%s) into %s", model_name, repo, cache)
    _with_retries(model_name, lambda: snapshot_download(
        repo, allow_patterns=patterns, cache_dir=cache, max_workers=1))
    if not cached():
        raise RuntimeError(f"{model_name} downloaded, but its files are incomplete in {cache}")


@lru_cache
def tokenizer_file() -> Path:
    """Path to the tokenizer.json used for token counts, downloading it if needed."""
    from huggingface_hub import hf_hub_download

    repo, cache = get_settings().tokenizer_model, str(models_dir())
    try:
        return Path(hf_hub_download(repo, "tokenizer.json", cache_dir=cache, local_files_only=True))
    except Exception:
        log.info("Downloading tokenizer for %s into %s", repo, cache)
        return Path(_with_retries(f"{repo} tokenizer", lambda: hf_hub_download(
            repo, "tokenizer.json", cache_dir=cache)))


def ensure_models(use_reranker: bool = True) -> None:
    """Make sure every model the app needs is in models_dir(). Instant when all are present."""
    s = get_settings()
    names = [s.embedding_model, s.sparse_model] + ([s.rerank_model] if use_reranker else [])
    for name in names:
        ensure_fastembed_model(name)
    tokenizer_file()
