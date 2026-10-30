"""Read canonical FinAgent chunks and adapt them to LlamaIndex nodes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from llama_index.core.schema import TextNode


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


def discover_chunk_files(processed_root: Path) -> list[Path]:
    """Return canonical chunk files in a stable order."""

    if not processed_root.is_dir():
        raise FileNotFoundError(f"Processed data directory not found: {processed_root}")
    return sorted(path for path in processed_root.rglob("chunks.jsonl") if path.is_file())


def load_chunks(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Load JSONL chunks using read-only file handles.

    Duplicate chunk IDs are rejected because LlamaIndex node IDs must identify a
    single canonical chunk.
    """

    chunks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for path in paths:
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                missing = REQUIRED_CHUNK_FIELDS.difference(value)
                if missing:
                    names = ", ".join(sorted(missing))
                    raise ValueError(f"{path}:{line_number} is missing fields: {names}")
                chunk_id = str(value["chunk_id"])
                if chunk_id in seen_ids:
                    raise ValueError(f"Duplicate chunk_id: {chunk_id}")
                if not str(value["text"]).strip():
                    raise ValueError(f"{path}:{line_number} contains an empty chunk")
                seen_ids.add(chunk_id)
                chunks.append(value)
    return chunks


def chunk_to_text_node(chunk: dict[str, Any]) -> TextNode:
    """Create a TextNode without changing the source chunk representation.

    All original fields are preserved: ``chunk_id`` becomes the node ID and is
    also retained in metadata, while ``text`` becomes node text. Metadata is
    excluded from embedding input so this experiment embeds the same text body
    as FinAgent's production indexer.
    """

    missing = REQUIRED_CHUNK_FIELDS.difference(chunk)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"Chunk is missing fields: {names}")

    metadata = {key: value for key, value in chunk.items() if key != "text"}
    metadata_keys = sorted(metadata)
    return TextNode(
        id_=str(chunk["chunk_id"]),
        text=str(chunk["text"]),
        metadata=metadata,
        excluded_embed_metadata_keys=metadata_keys,
        excluded_llm_metadata_keys=metadata_keys,
    )


def chunks_to_text_nodes(chunks: Iterable[dict[str, Any]]) -> list[TextNode]:
    return [chunk_to_text_node(chunk) for chunk in chunks]

