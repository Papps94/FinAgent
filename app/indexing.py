"""Incrementally embed canonical chunks and store them in Qdrant."""

import argparse
import hashlib
import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from app.embeddings import EmbeddingProvider, OpenAIEmbeddingProvider
from app.vector_store import (
    CollectionIdentity,
    QdrantVectorStore,
    VectorPoint,
)


DEFAULT_CHUNKS_PATH = Path("data/processed/airbus/2025/chunks.jsonl")
EMBEDDING_INPUT_VERSION = "chunk-text-v1"
REQUIRED_CHUNK_FIELDS = {
    "chunk_id",
    "company",
    "reporting_year",
    "document_type",
    "source_filename",
    "chunk_index",
    "page_start",
    "page_end",
    "page_numbers",
    "section_path",
    "content_type",
    "token_count",
    "source_spans",
    "text",
}


@dataclass(frozen=True)
class IndexingSummary:
    total_chunks: int
    embedded_chunks: int
    reused_chunks: int
    metadata_updates: int
    deleted_stale_chunks: int


def load_chunks(path: Path) -> list[dict[str, Any]]:
    """Load and validate canonical chunk JSONL."""
    chunks: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            chunk = json.loads(line)
            missing = REQUIRED_CHUNK_FIELDS - chunk.keys()
            if missing:
                raise ValueError(
                    f"Chunk record {line_number} is missing fields: {sorted(missing)}"
                )
            if not str(chunk["text"]).strip():
                raise ValueError(f"Chunk record {line_number} has empty text")
            chunks.append(chunk)

    if not chunks:
        raise ValueError("The chunk JSONL file contains no records")
    chunk_ids = [str(chunk["chunk_id"]) for chunk in chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Chunk IDs must be unique")
    return chunks


def load_chunk_files(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Load one or more canonical chunk files and validate global IDs."""
    path_list = list(paths)
    if not path_list:
        raise ValueError("At least one chunk JSONL path is required")

    chunks = [chunk for path in path_list for chunk in load_chunks(path)]
    chunk_ids = [str(chunk["chunk_id"]) for chunk in chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Chunk IDs must be unique across all input files")
    return chunks


def normalized_key(value: str) -> str:
    """Create a stable lowercase key for exact metadata filters."""
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def point_id_for_chunk(chunk_id: str) -> str:
    """Create the stable Qdrant UUID for a chunk ID."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"finagent://chunk/{chunk_id}"))


def embedding_input_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def document_id_for_chunk(chunk: dict[str, Any]) -> str:
    return ":".join(
        (
            normalized_key(str(chunk["company"])),
            str(chunk["reporting_year"]),
            str(chunk["source_filename"]),
        )
    )


def collection_identity(provider: EmbeddingProvider) -> CollectionIdentity:
    return CollectionIdentity(
        provider=provider.provider_name,
        model=provider.model_name,
        dimensions=provider.dimensions,
        input_version=EMBEDDING_INPUT_VERSION,
    )


def payload_for_chunk(
    chunk: dict[str, Any], provider: EmbeddingProvider
) -> dict[str, Any]:
    """Build the complete, JSON-compatible provenance payload."""
    return {
        **{field: chunk[field] for field in REQUIRED_CHUNK_FIELDS},
        "company_key": normalized_key(str(chunk["company"])),
        "document_type_key": normalized_key(str(chunk["document_type"])),
        "document_id": document_id_for_chunk(chunk),
        "embedding_provider": provider.provider_name,
        "embedding_model": provider.model_name,
        "embedding_dimensions": provider.dimensions,
        "embedding_input_version": EMBEDDING_INPUT_VERSION,
        "embedding_input_sha256": embedding_input_hash(str(chunk["text"])),
    }


def _payload_matches(existing: dict[str, Any], desired: dict[str, Any]) -> bool:
    return all(existing.get(key) == value for key, value in desired.items())


def _embedding_is_reusable(
    existing: dict[str, Any], desired: dict[str, Any]
) -> bool:
    keys = (
        "embedding_provider",
        "embedding_model",
        "embedding_dimensions",
        "embedding_input_version",
        "embedding_input_sha256",
    )
    return all(existing.get(key) == desired[key] for key in keys)


def _batched(values: list[Any], batch_size: int) -> Iterable[list[Any]]:
    for start in range(0, len(values), batch_size):
        yield values[start : start + batch_size]


def index_chunks(
    chunks: list[dict[str, Any]],
    provider: EmbeddingProvider,
    store: QdrantVectorStore,
    *,
    batch_size: int = 64,
    delete_stale: bool = True,
) -> IndexingSummary:
    """Incrementally synchronize complete chunk records into Qdrant."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    identity = collection_identity(provider)
    store.ensure_collection(identity)

    prepared = [
        (
            chunk,
            point_id_for_chunk(str(chunk["chunk_id"])),
            payload_for_chunk(chunk, provider),
        )
        for chunk in chunks
    ]
    existing = store.retrieve_payloads([point_id for _, point_id, _ in prepared])

    to_embed = [item for item in prepared if not _embedding_is_reusable(existing.get(item[1], {}), item[2])]
    reusable = [item for item in prepared if item not in to_embed]
    metadata_updates = [
        item
        for item in reusable
        if not _payload_matches(existing[item[1]], item[2])
    ]

    for batch in _batched(to_embed, batch_size):
        vectors = provider.embed_texts([str(chunk["text"]) for chunk, _, _ in batch])
        if len(vectors) != len(batch):
            raise ValueError("The embedding provider returned an unexpected count")
        if any(len(vector) != provider.dimensions for vector in vectors):
            raise ValueError("The embedding provider returned an invalid vector size")
        store.upsert(
            [
                VectorPoint(point_id=point_id, vector=vector, payload=payload)
                for (_, point_id, payload), vector in zip(batch, vectors, strict=True)
            ]
        )

    for _, point_id, payload in metadata_updates:
        store.update_payload(point_id, payload)

    deleted = 0
    if delete_stale:
        current_ids_by_document: dict[str, set[str]] = {}
        for _, point_id, payload in prepared:
            current_ids_by_document.setdefault(payload["document_id"], set()).add(point_id)
        for document_id, current_ids in current_ids_by_document.items():
            stale_ids = store.document_point_ids(document_id) - current_ids
            store.delete_points(sorted(stale_ids))
            deleted += len(stale_ids)

    return IndexingSummary(
        total_chunks=len(chunks),
        embedded_chunks=len(to_embed),
        reused_chunks=len(reusable),
        metadata_updates=len(metadata_updates),
        deleted_stale_chunks=deleted,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Incrementally embed chunk JSONL and index it in Qdrant."
    )
    parser.add_argument(
        "chunks_paths",
        type=Path,
        nargs="*",
        help=(
            "One or more chunk JSONL files. Defaults to the Airbus 2025 file "
            "when no paths are supplied."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--keep-stale",
        action="store_true",
        help="Do not remove stale points for documents present in this input.",
    )
    args = parser.parse_args()

    provider = OpenAIEmbeddingProvider()
    store = QdrantVectorStore.from_environment()
    chunk_paths = args.chunks_paths or [DEFAULT_CHUNKS_PATH]
    summary = index_chunks(
        load_chunk_files(chunk_paths),
        provider,
        store,
        batch_size=args.batch_size,
        delete_stale=not args.keep_stale,
    )
    print(json.dumps(summary.__dict__, indent=2))


if __name__ == "__main__":
    main()
