"""Independent end-to-end LlamaIndex RAG over the five-page VINCI PDF.

This module deliberately does not import FinAgent's production ``app`` package.
PDF reading, splitting, indexing, retrieval, and generation all use LlamaIndex
components. OpenAI-backed operations require an explicit paid-operation gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable, Sequence

from dotenv import load_dotenv
from llama_index.core import (
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.base.llms.base import BaseLLM
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode, Document, MetadataMode, NodeWithScore
from llama_index.readers.file import PDFReader


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PDF_ROOT = PROJECT_ROOT / "data" / "raw" / "vinci" / "2025"
DEFAULT_STORAGE_ROOT = Path(__file__).with_name("storage") / "vinci-2025"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_EMBEDDING_DIMENSIONS = 1536
DEFAULT_LLM_MODEL = "gpt-5-mini"
DEFAULT_CHUNK_SIZE = 600
DEFAULT_CHUNK_OVERLAP = 80
DEFAULT_TOP_K = 3
INDEX_SCHEMA_VERSION = "llamaindex-complete-rag-v1"
PAID_CONFIRMATION = "ALLOW_OPENAI_API_CHARGES"

# Prices per 1M tokens, checked against the official OpenAI pricing page on
# 2026-10-14. The CLI labels estimates with this date because prices can change.
PRICING_AS_OF = "2026-10-14"
EMBEDDING_INPUT_USD_PER_MILLION = Decimal("0.02")
GPT_5_MINI_INPUT_USD_PER_MILLION = Decimal("0.25")
GPT_5_MINI_OUTPUT_USD_PER_MILLION = Decimal("2.00")
GPT_5_6_TERRA_INPUT_USD_PER_MILLION = Decimal("2.00")
GPT_5_6_TERRA_OUTPUT_USD_PER_MILLION = Decimal("12.00")

# llama-index-llms-openai 0.7.8 predates GPT-5.6. Supplying the documented
# context window bypasses its stale local model registry. An empty
# reasoning_options mapping also makes OpenAIResponses omit sampling parameters
# that are incompatible with the model's default reasoning effort.
OPENAI_RESPONSES_MODEL_OVERRIDES: dict[str, dict[str, Any]] = {
    "gpt-5.6-terra": {
        "context_window": 1_050_000,
        "reasoning_options": {},
    }
}
MODEL_TOKEN_PRICES: dict[str, tuple[Decimal, Decimal]] = {
    "gpt-5-mini": (
        GPT_5_MINI_INPUT_USD_PER_MILLION,
        GPT_5_MINI_OUTPUT_USD_PER_MILLION,
    ),
    "gpt-5.6-terra": (
        GPT_5_6_TERRA_INPUT_USD_PER_MILLION,
        GPT_5_6_TERRA_OUTPUT_USD_PER_MILLION,
    ),
}


class PaidOperationApprovalRequired(RuntimeError):
    """Raised before constructing any OpenAI-backed component."""


class ExperimentConfigurationError(RuntimeError):
    """Raised for missing files, credentials, or incompatible persisted data."""


@dataclass(frozen=True)
class RagConfig:
    pdf_path: Path
    storage_root: Path = DEFAULT_STORAGE_ROOT
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS
    llm_model: str = DEFAULT_LLM_MODEL
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP

    def validate(self) -> None:
        if not self.pdf_path.is_file():
            raise ExperimentConfigurationError(f"PDF not found: {self.pdf_path}")
        if self.chunk_size <= 0:
            raise ExperimentConfigurationError("chunk_size must be positive")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ExperimentConfigurationError(
                "chunk_overlap must be non-negative and smaller than chunk_size"
            )
        if self.embedding_dimensions <= 0:
            raise ExperimentConfigurationError(
                "embedding_dimensions must be positive"
            )


@dataclass(frozen=True)
class SourceResult:
    rank: int
    node_id: str
    similarity_score: float | None
    page_label: str | None
    file_name: str | None
    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class IngestResult:
    reused: bool
    index_dir: Path
    manifest: dict[str, Any]


def default_pdf_path() -> Path:
    candidates = sorted(DEFAULT_PDF_ROOT.rglob("*.pdf"))
    if len(candidates) != 1:
        raise ExperimentConfigurationError(
            f"Expected exactly one VINCI PDF under {DEFAULT_PDF_ROOT}; found {len(candidates)}"
        )
    return candidates[0]


def require_paid_approval(allowed: bool, confirmation: str | None) -> None:
    if not allowed or confirmation != PAID_CONFIRMATION:
        raise PaidOperationApprovalRequired(
            "This operation can consume OpenAI API credit. Re-run with "
            f"--allow-paid-api --paid-confirmation {PAID_CONFIRMATION}"
        )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def index_fingerprint(config: RagConfig) -> str:
    config.validate()
    identity = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "source_sha256": file_sha256(config.pdf_path),
        "source_filename": config.pdf_path.name,
        "reader": "llama_index.readers.file.PDFReader",
        "splitter": "llama_index.core.node_parser.SentenceSplitter",
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "embedding_model": config.embedding_model,
        "embedding_dimensions": config.embedding_dimensions,
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()[:20]


def index_directory(config: RagConfig) -> Path:
    return config.storage_root / index_fingerprint(config)


def read_pdf(config: RagConfig) -> list[Document]:
    """Read one LlamaIndex Document per physical PDF page."""

    config.validate()
    reader = PDFReader(return_full_document=False)
    documents = reader.load_data(
        file=config.pdf_path,
        extra_info={
            "company": "VINCI",
            "reporting_year": 2025,
            "document_type": "consolidated financial statements",
            "source_filename": config.pdf_path.name,
        },
    )
    if not documents:
        raise ExperimentConfigurationError("LlamaIndex PDFReader returned no pages")
    return documents


def split_documents(config: RagConfig, documents: Sequence[Document]) -> list[BaseNode]:
    splitter = SentenceSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        include_metadata=True,
        include_prev_next_rel=True,
    )
    nodes = splitter.get_nodes_from_documents(list(documents), show_progress=False)
    if not nodes:
        raise ExperimentConfigurationError("SentenceSplitter returned no nodes")
    return nodes


def _token_count(text: str) -> int:
    """Count estimate tokens without making this offline module unloadable.

    Exact cl100k counting is preferred. Managed Windows environments may block
    tiktoken's native extension; UTF-8 bytes then provide a conservative upper
    bound for cost estimates without weakening the paid-operation gate.
    """
    try:
        import tiktoken

        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except (ImportError, OSError):
        return len(text.encode("utf-8"))


def estimate_costs(config: RagConfig, nodes: Sequence[BaseNode]) -> dict[str, Any]:
    embedding_tokens = sum(
        _token_count(node.get_content(metadata_mode=MetadataMode.EMBED))
        for node in nodes
    )
    embedding_cost = (
        Decimal(embedding_tokens)
        * EMBEDDING_INPUT_USD_PER_MILLION
        / Decimal(1_000_000)
    )

    largest_context = sorted(
        (
            _token_count(node.get_content(metadata_mode=MetadataMode.NONE))
            for node in nodes
        ),
        reverse=True,
    )[:DEFAULT_TOP_K]
    assumed_query_tokens = 30
    assumed_prompt_overhead = 500
    assumed_output_tokens = 300
    estimated_answer_input_tokens = (
        sum(largest_context) + assumed_query_tokens + assumed_prompt_overhead
    )
    token_prices = MODEL_TOKEN_PRICES.get(config.llm_model)
    if token_prices is not None:
        input_price, output_price = token_prices
        answer_input_cost = (
            Decimal(estimated_answer_input_tokens)
            * input_price
            / Decimal(1_000_000)
        )
        answer_output_cost = (
            Decimal(assumed_output_tokens)
            * output_price
            / Decimal(1_000_000)
        )
        answer_total: str | None = format(answer_input_cost + answer_output_cost, ".8f")
    else:
        answer_total = None
    return {
        "pricing_as_of": PRICING_AS_OF,
        "embedding": {
            "model": config.embedding_model,
            "estimated_input_tokens": embedding_tokens,
            "estimated_usd": format(embedding_cost, ".8f"),
        },
        "one_answer": {
            "model": config.llm_model,
            "assumed_top_k": DEFAULT_TOP_K,
            "estimated_input_tokens": estimated_answer_input_tokens,
            "assumed_output_tokens": assumed_output_tokens,
            "estimated_usd": answer_total,
            "note": (
                "An estimate using the largest chunks and default-model pricing; "
                "actual prompt, reasoning, cache, and output usage can differ."
            ),
        },
    }


def inspect_experiment(config: RagConfig) -> dict[str, Any]:
    documents = read_pdf(config)
    nodes = split_documents(config, documents)
    directory = index_directory(config)
    manifest = load_manifest(directory)
    return {
        "source_pdf": str(config.pdf_path),
        "source_sha256": file_sha256(config.pdf_path),
        "page_count": len(documents),
        "nonempty_page_count": sum(bool(document.text.strip()) for document in documents),
        "page_labels": [document.metadata.get("page_label") for document in documents],
        "node_count": len(nodes),
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "embedding_model": config.embedding_model,
        "llm_model": config.llm_model,
        "index_fingerprint": index_fingerprint(config),
        "index_dir": str(directory),
        "index_ready": manifest is not None,
        "cost_estimate": estimate_costs(config, nodes),
    }


def _openai_api_key() -> str:
    load_dotenv(PROJECT_ROOT / ".env")
    value = os.getenv("OPENAI_API_KEY")
    if not value:
        raise ExperimentConfigurationError("OPENAI_API_KEY is not configured")
    return value


def create_openai_embedding(config: RagConfig) -> BaseEmbedding:
    from llama_index.embeddings.openai import OpenAIEmbedding

    return OpenAIEmbedding(
        model=config.embedding_model,
        dimensions=config.embedding_dimensions,
        api_key=_openai_api_key(),
    )


def create_openai_llm(config: RagConfig) -> BaseLLM:
    from llama_index.llms.openai import OpenAIResponses

    model_overrides = OPENAI_RESPONSES_MODEL_OVERRIDES.get(config.llm_model, {})
    return OpenAIResponses(
        model=config.llm_model,
        temperature=0.0,
        max_output_tokens=600,
        api_key=_openai_api_key(),
        store=False,
        **model_overrides,
    )


def _manifest_path(directory: Path) -> Path:
    return directory / "manifest.json"


def load_manifest(directory: Path) -> dict[str, Any] | None:
    path = _manifest_path(directory)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_manifest(directory: Path, manifest: dict[str, Any]) -> None:
    path = _manifest_path(directory)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def ingest(
    config: RagConfig,
    *,
    allow_paid: bool,
    confirmation: str | None,
    embed_model_factory: Callable[[RagConfig], BaseEmbedding] | None = None,
) -> IngestResult:
    """Build and persist the index, or reuse an exact compatible index."""

    directory = index_directory(config)
    existing = load_manifest(directory)
    if existing is not None:
        return IngestResult(reused=True, index_dir=directory, manifest=existing)

    require_paid_approval(allow_paid, confirmation)
    documents = read_pdf(config)
    nodes = split_documents(config, documents)
    embedding = (embed_model_factory or create_openai_embedding)(config)
    index = VectorStoreIndex(nodes=nodes, embed_model=embedding, show_progress=False)
    directory.mkdir(parents=True, exist_ok=True)
    index.storage_context.persist(persist_dir=str(directory))
    manifest = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "source_pdf": str(config.pdf_path.resolve().relative_to(PROJECT_ROOT)),
        "source_filename": config.pdf_path.name,
        "source_sha256": file_sha256(config.pdf_path),
        "page_count": len(documents),
        "node_count": len(nodes),
        "reader": "PDFReader(return_full_document=False)",
        "splitter": "SentenceSplitter",
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "embedding_model": config.embedding_model,
        "embedding_dimensions": config.embedding_dimensions,
        "llm_model": config.llm_model,
        "index_fingerprint": index_fingerprint(config),
        "llama_index_core_version": version("llama-index-core"),
        "cost_estimate": estimate_costs(config, nodes),
    }
    _write_manifest(directory, manifest)
    return IngestResult(reused=False, index_dir=directory, manifest=manifest)


def load_persisted_index(
    config: RagConfig, embed_model: BaseEmbedding
) -> VectorStoreIndex:
    directory = index_directory(config)
    manifest = load_manifest(directory)
    if manifest is None:
        raise ExperimentConfigurationError(
            "No compatible persisted index. Run the ingest command first."
        )
    storage_context = StorageContext.from_defaults(persist_dir=str(directory))
    return load_index_from_storage(
        storage_context,
        embed_model=embed_model,
    )


def source_results(source_nodes: Sequence[NodeWithScore]) -> list[SourceResult]:
    results: list[SourceResult] = []
    for rank, item in enumerate(source_nodes, start=1):
        metadata = dict(item.node.metadata)
        page = metadata.get("page_label")
        results.append(
            SourceResult(
                rank=rank,
                node_id=item.node.node_id,
                similarity_score=float(item.score) if item.score is not None else None,
                page_label=str(page) if page is not None else None,
                file_name=str(metadata.get("file_name") or metadata.get("source_filename") or "")
                or None,
                text=item.node.get_content(metadata_mode=MetadataMode.NONE),
                metadata=metadata,
            )
        )
    return results


def retrieve(
    config: RagConfig,
    question: str,
    *,
    top_k: int,
    allow_paid: bool,
    confirmation: str | None,
    embed_model_factory: Callable[[RagConfig], BaseEmbedding] | None = None,
) -> list[SourceResult]:
    if not question.strip():
        raise ValueError("question must not be empty")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    require_paid_approval(allow_paid, confirmation)
    embedding = (embed_model_factory or create_openai_embedding)(config)
    index = load_persisted_index(config, embedding)
    retriever = index.as_retriever(similarity_top_k=top_k)
    return source_results(retriever.retrieve(question))


def ask(
    config: RagConfig,
    question: str,
    *,
    top_k: int,
    allow_paid: bool,
    confirmation: str | None,
    embed_model_factory: Callable[[RagConfig], BaseEmbedding] | None = None,
    llm_factory: Callable[[RagConfig], BaseLLM] | None = None,
) -> tuple[str, list[SourceResult]]:
    if not question.strip():
        raise ValueError("question must not be empty")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    require_paid_approval(allow_paid, confirmation)
    embedding = (embed_model_factory or create_openai_embedding)(config)
    llm = (llm_factory or create_openai_llm)(config)
    index = load_persisted_index(config, embedding)
    query_engine = index.as_query_engine(llm=llm, similarity_top_k=top_k)
    response = query_engine.query(question)
    return str(response), source_results(response.source_nodes)


def _print_sources(sources: Sequence[SourceResult], max_chars: int) -> None:
    print("\nRetrieved sources")
    print("-----------------")
    for source in sources:
        score = (
            f"{source.similarity_score:.6f}"
            if source.similarity_score is not None
            else "n/a"
        )
        print(
            f"[{source.rank}] page={source.page_label or 'unknown'} "
            f"score={score} node_id={source.node_id}"
        )
        print(f"    file={source.file_name or 'unknown'}")
        preview = source.text if max_chars <= 0 else source.text[:max_chars]
        print(preview.strip())
        if max_chars > 0 and len(source.text) > max_chars:
            print("... [truncated]")
        print()


def _config_from_args(args: argparse.Namespace) -> RagConfig:
    load_dotenv(PROJECT_ROOT / ".env")
    return RagConfig(
        pdf_path=args.pdf or default_pdf_path(),
        storage_root=args.storage_root,
        embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        llm_model=(
            args.llm_model
            or os.getenv("LLAMAINDEX_LLM_MODEL")
            or DEFAULT_LLM_MODEL
        ),
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Independent end-to-end LlamaIndex RAG over the VINCI FY2025 PDF."
    )
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--storage-root", type=Path, default=DEFAULT_STORAGE_ROOT)
    parser.add_argument(
        "--llm-model",
        help=(
            "OpenAI Responses API model for answer generation "
            f"(default: {DEFAULT_LLM_MODEL}; env: LLAMAINDEX_LLM_MODEL)."
        ),
    )
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("inspect", help="Read and split the PDF offline; show readiness and cost estimates.")

    ingest_parser = subparsers.add_parser("ingest", help="Build or reuse the persisted LlamaIndex index.")
    ingest_parser.add_argument("--allow-paid-api", action="store_true")
    ingest_parser.add_argument("--paid-confirmation")

    for command in ("retrieve", "ask"):
        command_parser = subparsers.add_parser(command)
        command_parser.add_argument("question")
        command_parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
        command_parser.add_argument("--max-source-chars", type=int, default=1200)
        command_parser.add_argument("--allow-paid-api", action="store_true")
        command_parser.add_argument("--paid-confirmation")
    return parser


def _run_cli(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = _config_from_args(args)
    if args.command == "inspect":
        print(json.dumps(inspect_experiment(config), ensure_ascii=False, indent=2))
        return 0
    if args.command == "ingest":
        result = ingest(
            config,
            allow_paid=args.allow_paid_api,
            confirmation=args.paid_confirmation,
        )
        status = "reused" if result.reused else "created"
        print(f"Index {status}: {result.index_dir}")
        print(json.dumps(result.manifest, ensure_ascii=False, indent=2))
        return 0
    if args.command == "retrieve":
        sources = retrieve(
            config,
            args.question,
            top_k=args.top_k,
            allow_paid=args.allow_paid_api,
            confirmation=args.paid_confirmation,
        )
        _print_sources(sources, args.max_source_chars)
        return 0
    answer, sources = ask(
        config,
        args.question,
        top_k=args.top_k,
        allow_paid=args.allow_paid_api,
        confirmation=args.paid_confirmation,
    )
    print("Answer")
    print("------")
    print(answer)
    _print_sources(sources, args.max_source_chars)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return _run_cli(argv)
    except (ExperimentConfigurationError, PaidOperationApprovalRequired, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
