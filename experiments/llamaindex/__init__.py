"""Offline LlamaIndex retrieval experiment.

This package deliberately does not import FinAgent's production ``app`` package.
"""

from llama_index.core.utils import set_global_tokenizer


def _configure_experiment_tokenizer() -> str:
    """Keep LlamaIndex usable when Windows blocks tiktoken's native DLL."""
    try:
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")
        set_global_tokenizer(lambda text: encoding.encode(text, disallowed_special=()))
        return "tiktoken"
    except (ImportError, OSError):
        # LlamaIndex splitters only require a stable sequence for token length.
        # Bytes deliberately overestimate model tokens and are safe for limits.
        set_global_tokenizer(lambda text: list(text.encode("utf-8")))
        return "utf8_bytes"


TOKENIZER_BACKEND = _configure_experiment_tokenizer()

from .evaluation import evaluate_cases
from .fake_embeddings import DeterministicHashEmbedding
from .retriever import OfflineLlamaIndexRetriever

__all__ = [
    "DeterministicHashEmbedding",
    "OfflineLlamaIndexRetriever",
    "evaluate_cases",
    "TOKENIZER_BACKEND",
]

