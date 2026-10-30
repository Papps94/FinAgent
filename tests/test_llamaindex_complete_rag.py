from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from experiments.llamaindex import TOKENIZER_BACKEND
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.llms import MockLLM
from pydantic import Field

pytest.importorskip("llama_index.readers.file")

from experiments.llamaindex.complete_rag import (
    DEFAULT_LLM_MODEL,
    PAID_CONFIRMATION,
    PaidOperationApprovalRequired,
    RagConfig,
    _config_from_args,
    ask,
    build_parser,
    create_openai_embedding,
    create_openai_llm,
    default_pdf_path,
    index_directory,
    index_fingerprint,
    ingest,
    inspect_experiment,
    read_pdf,
    retrieve,
    split_documents,
)


class LocalTestEmbedding(BaseEmbedding):
    dimensions: int = Field(default=32, ge=1)

    def __init__(self) -> None:
        super().__init__(model_name="local-test-embedding", dimensions=32)

    def _embed(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [((digest[index] / 255.0) * 2.0) - 1.0 for index in range(32)]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture(scope="module")
def pdf_path() -> Path:
    return default_pdf_path()


@pytest.fixture()
def config(pdf_path: Path, tmp_path: Path) -> RagConfig:
    return RagConfig(
        pdf_path=pdf_path,
        storage_root=tmp_path / "storage",
        embedding_model="local-test-embedding",
        embedding_dimensions=32,
        llm_model="mock-llm",
        chunk_size=600,
        chunk_overlap=80,
    )


def local_embedding(_: RagConfig) -> BaseEmbedding:
    return LocalTestEmbedding()


def test_llamaindex_pdf_reader_extracts_five_pages_with_provenance(
    config: RagConfig,
) -> None:
    documents = read_pdf(config)

    assert len(documents) == 5
    assert all(document.text.strip() for document in documents)
    assert [document.metadata["page_label"] for document in documents] == [
        "1",
        "2",
        "3",
        "4",
        "5",
    ]
    assert all(document.metadata["company"] == "VINCI" for document in documents)
    assert all(document.metadata["reporting_year"] == 2025 for document in documents)


def test_sentence_splitter_preserves_page_metadata(config: RagConfig) -> None:
    nodes = split_documents(config, read_pdf(config))

    assert len(nodes) >= 5
    assert all(node.text.strip() for node in nodes)
    assert all(node.metadata.get("page_label") in {"1", "2", "3", "4", "5"} for node in nodes)
    assert all(node.metadata.get("source_filename") == config.pdf_path.name for node in nodes)


def test_inspect_is_offline_and_reports_cost_and_index_readiness(
    config: RagConfig,
) -> None:
    result = inspect_experiment(config)

    assert result["page_count"] == 5
    assert result["nonempty_page_count"] == 5
    assert result["node_count"] >= 5
    assert result["index_ready"] is False
    assert result["cost_estimate"]["embedding"]["estimated_input_tokens"] > 0
    assert result["cost_estimate"]["embedding"]["estimated_usd"] != "0.00000000"


def test_paid_gate_runs_before_embedding_factory(config: RagConfig) -> None:
    calls = 0

    def forbidden_factory(_: RagConfig) -> BaseEmbedding:
        nonlocal calls
        calls += 1
        raise AssertionError("embedding factory should not be called")

    with pytest.raises(PaidOperationApprovalRequired):
        ingest(
            config,
            allow_paid=False,
            confirmation=None,
            embed_model_factory=forbidden_factory,
        )

    assert calls == 0
    assert not index_directory(config).exists()


def test_fake_embedding_index_persists_reloads_retrieves_and_answers(
    config: RagConfig,
) -> None:
    pdf_before = hashlib.sha256(config.pdf_path.read_bytes()).hexdigest()
    first = ingest(
        config,
        allow_paid=True,
        confirmation=PAID_CONFIRMATION,
        embed_model_factory=local_embedding,
    )

    assert not first.reused
    assert first.index_dir.is_dir()
    assert (first.index_dir / "manifest.json").is_file()
    assert first.manifest["page_count"] == 5
    assert first.manifest["node_count"] >= 5

    second = ingest(
        config,
        allow_paid=False,
        confirmation=None,
        embed_model_factory=lambda _: (_ for _ in ()).throw(
            AssertionError("a compatible index must be reused")
        ),
    )
    assert second.reused

    sources = retrieve(
        config,
        "What are VINCI total assets?",
        top_k=3,
        allow_paid=True,
        confirmation=PAID_CONFIRMATION,
        embed_model_factory=local_embedding,
    )
    assert len(sources) == 3
    assert all(source.page_label in {"1", "2", "3", "4", "5"} for source in sources)
    assert all(source.similarity_score is not None for source in sources)
    assert all(source.text for source in sources)

    answer_text, answer_sources = ask(
        config,
        "What are VINCI total assets?",
        top_k=2,
        allow_paid=True,
        confirmation=PAID_CONFIRMATION,
        embed_model_factory=local_embedding,
        llm_factory=lambda _: MockLLM(max_tokens=16),
    )
    assert answer_text
    assert len(answer_sources) == 2
    assert hashlib.sha256(config.pdf_path.read_bytes()).hexdigest() == pdf_before


def test_fingerprint_changes_with_splitter_or_source_identity(config: RagConfig) -> None:
    changed = RagConfig(
        **{
            **config.__dict__,
            "chunk_size": config.chunk_size + 100,
        }
    )

    assert index_fingerprint(config) != index_fingerprint(changed)


def test_llm_model_does_not_change_persisted_embedding_index(config: RagConfig) -> None:
    changed = replace(config, llm_model="gpt-5.6-terra")

    assert index_fingerprint(config) == index_fingerprint(changed)


def test_experiment_llm_model_has_own_default_env_and_cli_configuration(
    pdf_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "unrelated-production-model")
    monkeypatch.delenv("LLAMAINDEX_LLM_MODEL", raising=False)

    default_args = build_parser().parse_args(
        ["--pdf", str(pdf_path), "--storage-root", str(tmp_path), "inspect"]
    )
    assert _config_from_args(default_args).llm_model == DEFAULT_LLM_MODEL

    monkeypatch.setenv("LLAMAINDEX_LLM_MODEL", "experiment-env-model")
    assert _config_from_args(default_args).llm_model == "experiment-env-model"

    cli_args = build_parser().parse_args(
        [
            "--pdf",
            str(pdf_path),
            "--storage-root",
            str(tmp_path),
            "--llm-model",
            "gpt-5-mini",
            "inspect",
        ]
    )
    assert _config_from_args(cli_args).llm_model == "gpt-5-mini"


def test_complete_rag_module_does_not_import_production_app() -> None:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "experiments"
        / "llamaindex"
        / "complete_rag.py"
    )
    source = module_path.read_text(encoding="utf-8").casefold()

    assert "from app" not in source
    assert "import app" not in source


def test_cost_token_count_has_portable_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins
    from experiments.llamaindex.complete_rag import _token_count

    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "tiktoken":
            raise ImportError("native extension blocked")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    assert _token_count("Aé") == 3


@pytest.mark.skipif(
    TOKENIZER_BACKEND != "tiktoken",
    reason="LlamaIndex OpenAI plugin imports the blocked native tiktoken extension",
)
def test_openai_integrations_can_be_configured_without_network(
    config: RagConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "experiments.llamaindex.complete_rag._openai_api_key",
        lambda: "offline-placeholder-not-a-real-key",
    )

    openai_config = replace(
        config,
        embedding_model="text-embedding-3-small",
        embedding_dimensions=1536,
        llm_model="gpt-5-mini",
    )
    embedding = create_openai_embedding(openai_config)
    llm = create_openai_llm(openai_config)

    assert embedding.model_name == openai_config.embedding_model
    assert llm.model == openai_config.llm_model


@pytest.mark.skipif(
    TOKENIZER_BACKEND != "tiktoken",
    reason="LlamaIndex OpenAI plugin imports the blocked native tiktoken extension",
)
def test_gpt_5_6_terra_uses_explicit_metadata_without_network(
    config: RagConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "experiments.llamaindex.complete_rag._openai_api_key",
        lambda: "offline-placeholder-not-a-real-key",
    )
    terra_config = replace(config, llm_model="gpt-5.6-terra")

    llm = create_openai_llm(terra_config)
    request = llm._get_model_kwargs()

    assert llm.model == "gpt-5.6-terra"
    assert llm.metadata.context_window == 1_050_000
    assert request["model"] == "gpt-5.6-terra"
    assert "temperature" not in request
    assert "top_p" not in request
