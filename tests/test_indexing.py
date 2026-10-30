"""Tests for incremental, idempotent chunk indexing."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from app.indexing import (
    DEFAULT_CHUNKS_PATH,
    index_chunks,
    load_chunk_files,
    point_id_for_chunk,
)
from app.vector_store import IncompatibleCollectionError, QdrantVectorStore


class FakeEmbeddingProvider:
    provider_name = "fake"
    model_name = "fake-model"
    dimensions = 3

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.fail = False

    def embed_texts(self, texts):
        values = list(texts)
        self.calls.append(values)
        if self.fail:
            raise RuntimeError("fake embedding failure")
        return [
            [1.0, 0.0, 0.0] if "Revenue" in text else [0.0, 1.0, 0.0]
            for text in values
        ]


def chunk(
    chunk_id: str,
    text: str,
    *,
    company: str = "Airbus",
    reporting_year: int = 2025,
    source_filename: str = "report.pdf",
) -> dict:
    return {
        "chunk_id": chunk_id,
        "company": company,
        "reporting_year": reporting_year,
        "document_type": "FY financial report",
        "source_filename": source_filename,
        "chunk_index": 1,
        "page_start": 1,
        "page_end": 1,
        "page_numbers": [1],
        "section_path": ["Financial statements"],
        "content_type": "narrative",
        "token_count": 10,
        "source_spans": [{"page_number": 1, "line_start": 1, "line_end": 2}],
        "text": text,
    }


def memory_store() -> QdrantVectorStore:
    return QdrantVectorStore(
        QdrantClient(":memory:"),
        "chunks",
        create_payload_indexes=False,
    )


def write_chunks(path: Path, chunks: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(chunk) + "\n" for chunk in chunks),
        encoding="utf-8",
    )


def test_default_path_preserves_airbus_2025_behavior() -> None:
    assert DEFAULT_CHUNKS_PATH == Path(
        "data/processed/airbus/2025/chunks.jsonl"
    )


def test_load_chunk_files_combines_multiple_documents(tmp_path: Path) -> None:
    airbus_2024 = chunk(
        "airbus-2024-1",
        "Revenue in 2024.",
        reporting_year=2024,
        source_filename="airbus-2024.pdf",
    )
    safran_2025 = chunk(
        "safran-2025-1",
        "Revenue in 2025.",
        company="Safran",
        source_filename="safran-2025.pdf",
    )
    first_path = tmp_path / "airbus.jsonl"
    second_path = tmp_path / "safran.jsonl"
    write_chunks(first_path, [airbus_2024])
    write_chunks(second_path, [safran_2025])

    loaded = load_chunk_files([first_path, second_path])

    assert [item["chunk_id"] for item in loaded] == [
        "airbus-2024-1",
        "safran-2025-1",
    ]


def test_load_chunk_files_rejects_duplicate_ids_across_files(
    tmp_path: Path,
) -> None:
    first_path = tmp_path / "first.jsonl"
    second_path = tmp_path / "second.jsonl"
    write_chunks(first_path, [chunk("duplicate", "Airbus revenue.")])
    write_chunks(
        second_path,
        [chunk("duplicate", "Safran revenue.", company="Safran")],
    )

    with pytest.raises(ValueError, match="unique across all input files"):
        load_chunk_files([first_path, second_path])


def test_indexing_is_incremental_and_metadata_changes_reuse_vectors() -> None:
    store = memory_store()
    provider = FakeEmbeddingProvider()
    chunks = [chunk("one", "Revenue increased."), chunk("two", "Debt decreased.")]

    first = index_chunks(chunks, provider, store, batch_size=1)
    second = index_chunks(chunks, provider, store, batch_size=1)

    changed_metadata = deepcopy(chunks)
    changed_metadata[0]["content_type"] = "mixed"
    third = index_chunks(changed_metadata, provider, store, batch_size=1)

    assert first.embedded_chunks == 2
    assert second.embedded_chunks == 0
    assert second.reused_chunks == 2
    assert third.embedded_chunks == 0
    assert third.metadata_updates == 1
    assert len(provider.calls) == 2
    payload = store.retrieve_payloads([point_id_for_chunk("one")])[
        point_id_for_chunk("one")
    ]
    assert payload["content_type"] == "mixed"


def test_changed_text_embeds_only_changed_chunk() -> None:
    store = memory_store()
    provider = FakeEmbeddingProvider()
    chunks = [chunk("one", "Revenue increased."), chunk("two", "Debt decreased.")]
    index_chunks(chunks, provider, store)
    provider.calls.clear()

    changed = deepcopy(chunks)
    changed[1]["text"] = "Debt increased."
    summary = index_chunks(changed, provider, store)

    assert summary.embedded_chunks == 1
    assert provider.calls == [["Debt increased."]]


def test_stale_chunks_are_deleted_only_after_successful_embedding() -> None:
    store = memory_store()
    provider = FakeEmbeddingProvider()
    chunks = [chunk("one", "Revenue increased."), chunk("two", "Debt decreased.")]
    index_chunks(chunks, provider, store)

    provider.fail = True
    changed = [chunk("one", "Revenue changed.")]
    with pytest.raises(RuntimeError):
        index_chunks(changed, provider, store)

    assert point_id_for_chunk("two") in store.retrieve_payloads(
        [point_id_for_chunk("two")]
    )

    provider.fail = False
    summary = index_chunks(changed, provider, store)
    assert summary.deleted_stale_chunks == 1
    assert store.retrieve_payloads([point_id_for_chunk("two")]) == {}


def test_stale_cleanup_is_scoped_to_the_included_document() -> None:
    store = memory_store()
    provider = FakeEmbeddingProvider()
    airbus = chunk(
        "airbus-2024-one",
        "Revenue increased.",
        reporting_year=2024,
        source_filename="airbus-2024.pdf",
    )
    safran = chunk(
        "safran-2025-one",
        "Revenue increased.",
        company="Safran",
        source_filename="safran-2025.pdf",
    )
    index_chunks([airbus, safran], provider, store)

    changed_airbus = deepcopy(airbus)
    changed_airbus["text"] = "Revenue changed."
    index_chunks([changed_airbus], provider, store)

    assert store.retrieve_payloads([point_id_for_chunk("safran-2025-one")])


def test_different_model_cannot_reuse_or_recreate_collection() -> None:
    store = memory_store()
    provider = FakeEmbeddingProvider()
    index_chunks([chunk("one", "Revenue increased.")], provider, store)
    provider.model_name = "other-model"

    with pytest.raises(IncompatibleCollectionError):
        index_chunks([chunk("one", "Revenue increased.")], provider, store)
