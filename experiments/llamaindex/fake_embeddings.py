"""Deterministic, local embeddings for learning and offline tests only."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

from llama_index.core.embeddings import BaseEmbedding
from pydantic import Field


_TOKEN_PATTERN = re.compile(r"[\w]+", re.UNICODE)


class DeterministicHashEmbedding(BaseEmbedding):
    """A signed feature-hashing bag-of-words embedding.

    This is a reproducible lexical baseline, not a semantic model. Tokens and
    adjacent token pairs are SHA-256 hashed into a fixed-size vector. Feature
    counts are log-scaled and the final vector is L2-normalized.
    """

    dimensions: int = Field(default=512, ge=32)

    def __init__(self, dimensions: int = 512, **kwargs: object) -> None:
        super().__init__(
            model_name="deterministic-hash-embedding-v1",
            dimensions=dimensions,
            **kwargs,
        )

    def _embed(self, text: str) -> list[float]:
        tokens = [token.casefold() for token in _TOKEN_PATTERN.findall(text)]
        features = tokens + [f"{left}::{right}" for left, right in zip(tokens, tokens[1:])]
        counts = Counter(features)
        vector = [0.0] * self.dimensions

        for feature, count in counts.items():
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            position = int.from_bytes(digest[:8], "big") % self.dimensions
            sign = 1.0 if digest[8] & 1 else -1.0
            vector[position] += sign * (1.0 + math.log(count))

        norm = math.sqrt(sum(component * component for component in vector))
        if norm:
            return [component / norm for component in vector]
        return vector

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed(text)

