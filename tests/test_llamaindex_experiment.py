from __future__ import annotations

import hashlib
import json
import socket
from datetime import datetime, timezone
from pathlib import Path

import pytest

pytest.importorskip("llama_index.core")

from experiments.llamaindex.corpus import (
    chunk_to_text_node,
    chunks_to_text_nodes,
    discover_chunk_files,
    load_chunks,
)
from experiments.llamaindex.dataset import validate_fact_derived_cases
from experiments.llamaindex.evaluation import (
    evaluate_cases,
    hit_at_k,
    load_evaluation_cases,
    metadata_filter_correctness,
    provenance_correctness,
    recall_at_k,
    reciprocal_rank,
)
from experiments.llamaindex.fake_embeddings import DeterministicHashEmbedding
from experiments.llamaindex.models import EvaluationCase, RetrievalHit
from experiments.llamaindex.retriever import OfflineLlamaIndexRetriever
from experiments.llamaindex.runner import PROJECT_ROOT, run_experiment


def _chunk(
    chunk_id: str,
    text: str,
    *,
    company: str = "Example Co",
    year: int = 2025,
    page: int = 1,
) -> dict[str, object]:
    return {
        "chunk_id": chunk_id,
        "company": company,
        "reporting_year": year,
        "document_type": "annual report",
        "source_filename": "example.pdf",
        "chunk_index": 1,
        "page_start": page,
        "page_end": page,
        "page_numbers": [page],
        "section_path": ["Financial statements"],
        "content_type": "table",
        "token_count": 12,
        "source_spans": [{"page_number": page, "start": 0, "end": len(text)}],
        "text": text,
    }


def _fingerprint(path: Path) -> tuple[str, int, int]:
    return (
        hashlib.sha256(path.read_bytes()).hexdigest(),
        path.stat().st_size,
        path.stat().st_mtime_ns,
    )


def test_chunk_loader_and_text_node_preserve_id_text_and_provenance(tmp_path: Path) -> None:
    source = tmp_path / "chunks.jsonl"
    chunk = _chunk("chunk-1", "Revenue was EUR 100 million.", page=7)
    source.write_text(json.dumps(chunk) + "\n", encoding="utf-8")
    before = _fingerprint(source)

    loaded = load_chunks([source])
    node = chunk_to_text_node(loaded[0])

    assert node.node_id == "chunk-1"
    assert node.text == chunk["text"]
    assert node.metadata["chunk_id"] == "chunk-1"
    assert node.metadata["page_numbers"] == [7]
    assert "text" not in node.metadata
    assert set(node.excluded_embed_metadata_keys) == set(node.metadata)
    assert _fingerprint(source) == before


def test_fake_embeddings_are_deterministic_local_and_lexical() -> None:
    model = DeterministicHashEmbedding(dimensions=128)

    first = model.get_query_embedding("revenue total assets")
    second = model.get_query_embedding("revenue total assets")
    different = model.get_query_embedding("employee safety incidents")

    assert first == second
    assert first != different
    assert len(first) == 128
    assert sum(value * value for value in first) == pytest.approx(1.0)


def test_llamaindex_retriever_returns_scores_metadata_and_applies_filters() -> None:
    chunks = [
        _chunk("airbus-revenue", "Revenue revenue sales EUR million", company="Airbus"),
        _chunk("airbus-assets", "Total assets balance sheet EUR million", company="Airbus"),
        _chunk("safran-revenue", "Revenue revenue sales EUR million", company="Safran"),
    ]
    retriever = OfflineLlamaIndexRetriever(
        chunks_to_text_nodes(chunks),
        embed_model=DeterministicHashEmbedding(dimensions=128),
    )

    hits = retriever.retrieve(
        "revenue sales", top_k=2, filters={"company": "Airbus", "reporting_year": 2025}
    )

    assert hits[0].chunk_id == "airbus-revenue"
    assert hits[0].similarity_score is not None
    assert all(hit.metadata["company"] == "Airbus" for hit in hits)
    assert all(hit.metadata["reporting_year"] == 2025 for hit in hits)


def test_metrics_have_explicit_expected_values() -> None:
    good_metadata = _chunk("expected", "text")
    good_metadata.pop("text")
    hits = [
        RetrievalHit("other", 0.9, {**good_metadata, "chunk_id": "other"}),
        RetrievalHit("expected", 0.8, good_metadata),
    ]
    relevant = {"expected", "not-retrieved"}

    assert hit_at_k(hits, relevant) == 1.0
    assert recall_at_k(hits, relevant) == 0.5
    assert reciprocal_rank(hits, relevant) == 0.5
    assert metadata_filter_correctness(hits, {"company": "Example Co"}) == 1.0
    assert provenance_correctness(hits) == 1.0


def test_evaluation_aggregates_cases() -> None:
    chunk = _chunk("revenue", "Revenue for the year was EUR 100 million.")
    retriever = OfflineLlamaIndexRetriever(
        chunks_to_text_nodes([chunk]),
        embed_model=DeterministicHashEmbedding(dimensions=64),
    )
    case = EvaluationCase(
        case_id="case-1",
        question="revenue for the year",
        filters={"company": "Example Co", "reporting_year": 2025},
        relevant_chunk_ids=("revenue",),
        expected_provenance={
            "revenue": {
                "company": "Example Co",
                "reporting_year": 2025,
                "page_numbers": [1],
            }
        },
        ground_truth={"fact_record_path": "facts.jsonl", "fact_id": "fact-1"},
        manual_review_required=True,
        review_note="Synthetic unit-test judgment.",
    )

    result = evaluate_cases(retriever, [case], top_k=1)

    assert result["aggregate"]["hit_at_k"] == 1.0
    assert result["aggregate"]["recall_at_k"] == 1.0
    assert result["aggregate"]["reciprocal_rank"] == 1.0
    assert result["aggregate"]["metadata_filter_correctness"] == 1.0
    assert result["aggregate"]["provenance_correctness"] == 1.0
    assert result["aggregate"]["expected_provenance_correctness"] == 1.0


def test_checked_in_cases_are_backed_by_verified_facts_and_existing_chunks() -> None:
    chunk_paths = discover_chunk_files(PROJECT_ROOT / "data" / "processed")
    chunks = load_chunks(chunk_paths)
    cases = load_evaluation_cases(
        PROJECT_ROOT / "experiments" / "llamaindex" / "evaluation_cases.jsonl"
    )

    validate_fact_derived_cases(cases, chunks=chunks, project_root=PROJECT_ROOT)

    assert len(cases) == 8
    assert all(case.manual_review_required for case in cases)


def test_real_offline_run_does_not_modify_production_data_or_use_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chunk_paths = discover_chunk_files(PROJECT_ROOT / "data" / "processed")
    fact_paths = sorted((PROJECT_ROOT / "data" / "processed").rglob("facts.jsonl"))
    protected_paths = [*chunk_paths, *fact_paths]
    before = {path: _fingerprint(path) for path in protected_paths}

    def deny_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("The offline experiment attempted network access")

    monkeypatch.setattr(socket, "create_connection", deny_network)
    monkeypatch.setattr(socket.socket, "connect", deny_network)

    output_path, result = run_experiment(
        chunk_paths=chunk_paths,
        dataset_path=PROJECT_ROOT
        / "experiments"
        / "llamaindex"
        / "evaluation_cases.jsonl",
        output_dir=tmp_path,
        top_k=3,
        dimensions=64,
        now=datetime(2026, 10, 14, 12, 0, tzinfo=timezone.utc),
    )

    assert output_path == tmp_path / "results-v1-20261014T120000Z.json"
    assert output_path.is_file()
    assert result["corpus"]["chunk_count"] == 1326
    assert result["dataset"]["case_count"] == 8
    assert {path: _fingerprint(path) for path in protected_paths} == before


def test_experiment_source_has_no_production_service_imports() -> None:
    experiment_root = PROJECT_ROOT / "experiments" / "llamaindex"
    milestone_one_modules = (
        "corpus.py",
        "dataset.py",
        "evaluation.py",
        "fake_embeddings.py",
        "models.py",
        "retriever.py",
        "runner.py",
    )
    source = "\n".join(
        (experiment_root / name).read_text(encoding="utf-8")
        for name in milestone_one_modules
    ).casefold()

    assert "from app" not in source
    assert "import app" not in source
    assert "import openai" not in source
    assert "qdrant_client" not in source
    assert "load_dotenv" not in source
