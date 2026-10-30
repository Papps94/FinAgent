"""Small paid-gated comparison of FinAgent and the independent LlamaIndex RAG."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import models

from app.embeddings import OpenAIEmbeddingProvider
from app.indexing import collection_identity, normalized_key
from app.llm import DEFAULT_MODEL as FINAGENT_DEFAULT_MODEL
from app.llm import answer_with_tools
from app.vector_store import QdrantVectorStore
from experiments.llamaindex.complete_rag import (
    PAID_CONFIRMATION,
    RagConfig,
    ask as llamaindex_ask,
    create_openai_embedding,
    create_openai_llm,
    default_pdf_path,
    index_directory,
    load_manifest,
    require_paid_approval,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FACTS_PATH = PROJECT_ROOT / "data" / "processed" / "vinci" / "2025" / "facts.jsonl"
VINCI_CHUNKS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "vinci"
    / "2025"
    / "documents"
    / "cce31944-6341-5555-a33f-79a64b1b0e28"
    / "chunks.jsonl"
)
RESULTS_DIR = Path(__file__).with_name("results")
MODEL = "gpt-5.6-terra"
DEFAULT_TOP_K = 5


@dataclass(frozen=True)
class ComparisonCase:
    case_id: str
    question: str
    concept: str
    include_comparative_value: bool = False


CASES = (
    ComparisonCase("vinci_total_assets_2025", "What were VINCI's total assets in 2025?", "total_assets"),
    ComparisonCase("vinci_total_revenue_2025", "What was VINCI's total revenue in 2025?", "total_revenue"),
    ComparisonCase(
        "vinci_parent_net_income_2025",
        "What was VINCI's net income attributable to owners of the parent in 2025?",
        "net_income",
    ),
    ComparisonCase(
        "vinci_total_equity_2025",
        "What was VINCI's total equity at 31 December 2025?",
        "total_equity",
    ),
    ComparisonCase(
        "vinci_revenue_change_2024_2025",
        "How did VINCI's total revenue change between 2024 and 2025?",
        "total_revenue",
        include_comparative_value=True,
    ),
)


class UsageRecorder:
    """Collect only endpoint, model, and token counts from API responses."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def record(self, endpoint: str, response: Any) -> None:
        usage = getattr(response, "usage", None)
        values: dict[str, Any] = {}
        for name in (
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "prompt_tokens",
        ):
            value = getattr(usage, name, None)
            if value is not None:
                values[name] = int(value)
        self.calls.append(
            {
                "endpoint": endpoint,
                "model": getattr(response, "model", None),
                "usage": values or None,
            }
        )

    def result(self) -> dict[str, Any]:
        totals: dict[str, int] = {}
        for call in self.calls:
            for name, value in (call["usage"] or {}).items():
                totals[name] = totals.get(name, 0) + value
        return {"call_count": len(self.calls), "totals": totals, "calls": self.calls}


class _TrackedResource:
    def __init__(self, resource: Any, endpoint: str, recorder: UsageRecorder) -> None:
        self._resource = resource
        self._endpoint = endpoint
        self._recorder = recorder

    def create(self, **kwargs: Any) -> Any:
        response = self._resource.create(**kwargs)
        self._recorder.record(self._endpoint, response)
        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._resource, name)


class TrackingOpenAIClient:
    """Transparent OpenAI client wrapper that never records request content."""

    def __init__(self, api_key: str, recorder: UsageRecorder) -> None:
        self._client = OpenAI(api_key=api_key)
        self.responses = _TrackedResource(self._client.responses, "responses", recorder)
        self.embeddings = _TrackedResource(self._client.embeddings, "embeddings", recorder)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def _read_verified_references() -> dict[str, dict[str, Any]]:
    references: dict[str, dict[str, Any]] = {}
    for line in FACTS_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        fact = record["fact"]
        if record["verification_status"] != "verified" or fact["status"] != "available":
            continue
        references[fact["concept"]] = record
    return references


def _reference_for(case: ComparisonCase, references: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if case.concept == "total_revenue":
        chunk = next(
            json.loads(line)
            for line in VINCI_CHUNKS_PATH.read_text(encoding="utf-8-sig").splitlines()
            if line.strip() and json.loads(line)["chunk_id"].endswith("-0001")
        )
        evidence = "Total revenue 75,372 72,459"
        if evidence not in chunk["text"]:
            raise ValueError("VINCI total-revenue evidence is missing from its source chunk")
        return {
            "status": "reviewed_statement_evidence",
            "concept": "total_revenue",
            "expected_values": ["75372", "72459"] if case.include_comparative_value else ["75372"],
            "currency": "EUR",
            "scale": "million",
            "accounting_basis": "ifrs",
            "consolidation_scope": "consolidated",
            "attribution_scope": "not_applicable",
            "chunk_id": chunk["chunk_id"],
            "page_numbers": [1],
            "evidence_text": evidence,
            "source_filename": chunk["source_filename"],
            "distinction_note": (
                "Total revenue includes concession subsidiaries' revenue from works "
                "performed by non-Group companies; it is distinct from the Revenue row."
            ),
        }
    record = references[case.concept]
    fact = record["fact"]
    provenance = fact["provenance"][0]
    expected_values = [str(fact["value"])]
    if case.include_comparative_value:
        numbers = re.findall(r"(?<!\d)(\d{1,3}(?:,\d{3})+)(?!\d)", provenance["evidence_text"])
        expected_values = [number.replace(",", "") for number in numbers[:2]]
    return {
        "status": "verified_fact_evidence",
        "concept": case.concept,
        "expected_values": expected_values,
        "currency": fact["currency"],
        "scale": fact["scale"],
        "accounting_basis": fact["accounting_basis"],
        "consolidation_scope": fact["consolidation_scope"],
        "attribution_scope": fact["attribution_scope"],
        "chunk_id": provenance["chunk_id"],
        "page_numbers": provenance["page_numbers"],
        "evidence_text": provenance["evidence_text"],
    }


def _reference_value_coverage(answer: str, expected_values: list[str]) -> dict[str, Any]:
    normalized = re.sub(r"[\s,._]", "", answer.casefold())
    missing = [value for value in expected_values if value not in normalized]
    return {
        "all_reference_values_present": not missing,
        "missing_reference_values": missing,
        "interpretation": (
            "Literal value coverage is a screening signal only; factual correctness "
            "still requires manual review of units, labels, period, and wording."
        ),
    }


def _retrieval_assessment(source_pages: list[list[int]], reference_pages: list[int]) -> dict[str, Any]:
    retrieved = sorted({page for pages in source_pages for page in pages})
    overlap = sorted(set(retrieved) & set(reference_pages))
    return {
        "retrieved_pages": retrieved,
        "reference_pages": reference_pages,
        "reference_page_overlap": overlap,
        "has_reference_page_overlap": bool(overlap),
        "interpretation": (
            "Page overlap measures evidence retrieval, not answer correctness; "
            "similarity scores are not comparable across the two indexes."
        ),
    }


def readiness() -> dict[str, Any]:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key_present = bool(os.getenv("OPENAI_API_KEY"))
    configured_model = os.getenv("OPENAI_MODEL", FINAGENT_DEFAULT_MODEL)
    config = RagConfig(pdf_path=default_pdf_path(), llm_model=MODEL)
    directory = index_directory(config)
    manifest = load_manifest(directory)

    checks: dict[str, Any] = {
        "api_key_present": api_key_present,
        "finagent_model": configured_model,
        "finagent_model_matches": configured_model == MODEL,
        "facts_available": FACTS_PATH.is_file(),
        "llamaindex_model": config.llm_model,
        "llamaindex_index_dir": str(directory),
        "llamaindex_index_ready": manifest is not None,
        "llamaindex_index_fingerprint": manifest.get("index_fingerprint") if manifest else None,
        "qdrant_ready": False,
        "qdrant_vinci_2025_points": None,
    }

    if api_key_present:
        try:
            provider = OpenAIEmbeddingProvider()
            store = QdrantVectorStore.from_environment()
            store.validate_collection(collection_identity(provider))
            result = store.client.count(
                collection_name=store.collection_name,
                count_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="company_key",
                            match=models.MatchValue(value=normalized_key("VINCI")),
                        ),
                        models.FieldCondition(
                            key="reporting_year",
                            match=models.MatchValue(value=2025),
                        ),
                    ]
                ),
                exact=True,
            )
            checks["qdrant_ready"] = True
            checks["qdrant_vinci_2025_points"] = int(result.count)
        except Exception as exc:
            checks["qdrant_error_type"] = type(exc).__name__

    required = (
        checks["api_key_present"],
        checks["finagent_model_matches"],
        checks["facts_available"],
        checks["llamaindex_index_ready"],
        checks["qdrant_ready"],
        bool(checks["qdrant_vinci_2025_points"]),
    )
    return {"ready": all(required), "checks": checks, "paid_api_called": False}


def _run_finagent(question: str, api_key: str) -> dict[str, Any]:
    recorder = UsageRecorder()
    client = TrackingOpenAIClient(api_key, recorder)
    provider = OpenAIEmbeddingProvider(client=client)
    store = QdrantVectorStore.from_environment()
    started = perf_counter()
    generated = answer_with_tools(
        question,
        client=client,
        provider=provider,
        store=store,
    )
    latency_ms = (perf_counter() - started) * 1000
    sources = [source.model_dump() for source in generated.sources]
    return {
        "answer": generated.answer,
        "sources": sources,
        "latency_ms": round(latency_ms, 3),
        "api_usage": recorder.result(),
    }


def _run_llamaindex(question: str, api_key: str, top_k: int) -> dict[str, Any]:
    recorder = UsageRecorder()
    client = TrackingOpenAIClient(api_key, recorder)
    config = RagConfig(pdf_path=default_pdf_path(), llm_model=MODEL)

    def embedding_factory(current: RagConfig) -> Any:
        embedding = create_openai_embedding(current)
        embedding._client = client
        return embedding

    def llm_factory(current: RagConfig) -> Any:
        llm = create_openai_llm(current)
        llm._client = client
        return llm

    started = perf_counter()
    answer, sources = llamaindex_ask(
        config,
        question,
        top_k=top_k,
        allow_paid=True,
        confirmation=PAID_CONFIRMATION,
        embed_model_factory=embedding_factory,
        llm_factory=llm_factory,
    )
    latency_ms = (perf_counter() - started) * 1000
    return {
        "answer": answer,
        "sources": [asdict(source) for source in sources],
        "latency_ms": round(latency_ms, 3),
        "api_usage": recorder.result(),
    }


def _safe_system_run(run: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        return run()
    except Exception as exc:
        return {"error_type": type(exc).__name__}


def run_comparison(*, top_k: int, allow_paid: bool, confirmation: str | None) -> Path:
    require_paid_approval(allow_paid, confirmation)
    state = readiness()
    if not state["ready"]:
        raise RuntimeError("Comparison readiness checks failed")
    api_key = os.environ["OPENAI_API_KEY"]
    references = _read_verified_references()
    now = datetime.now(timezone.utc)
    result: dict[str, Any] = {
        "schema_version": "finagent-llamaindex-rag-comparison-v1",
        "created_at": now.isoformat().replace("+00:00", "Z"),
        "model": MODEL,
        "llamaindex_top_k": top_k,
        "finagent_top_k": "selected by the existing tool call; normally 5",
        "readiness": state,
        "method_notes": [
            "Both systems receive the exact same question text.",
            "FinAgent and LlamaIndex retain their existing retrieval, chunking, and prompts.",
            "Similarity scores are recorded but are not compared across indexes.",
            "Reference-value coverage is not treated as proof of factual correctness.",
        ],
        "cases": [],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = RESULTS_DIR / f"rag-comparison-{now.strftime('%Y%m%dT%H%M%SZ')}.json"

    for case in CASES:
        reference = _reference_for(case, references)
        finagent = _safe_system_run(lambda: _run_finagent(case.question, api_key))
        llamaindex = _safe_system_run(
            lambda: _run_llamaindex(case.question, api_key, top_k)
        )
        for system in (finagent, llamaindex):
            if "answer" not in system:
                continue
            page_lists = [
                source.get("page_numbers")
                or ([int(source["page_label"])] if source.get("page_label") else [])
                for source in system["sources"]
            ]
            system["answer_reference_value_coverage"] = _reference_value_coverage(
                system["answer"], reference["expected_values"]
            )
            system["retrieval_assessment"] = _retrieval_assessment(
                page_lists, reference["page_numbers"]
            )
        result["cases"].append(
            {
                "case_id": case.case_id,
                "question": case.question,
                "reference": reference,
                "finagent": finagent,
                "llamaindex": llamaindex,
                "factual_correctness": "requires_manual_review",
            }
        )
        temporary = output.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("readiness", help="Run free, read-only readiness checks.")
    run_parser = subparsers.add_parser("run", help="Run the paid five-question comparison.")
    run_parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    run_parser.add_argument("--allow-paid-api", action="store_true")
    run_parser.add_argument("--paid-confirmation")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "readiness":
        report = readiness()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ready"] else 2
    try:
        output = run_comparison(
            top_k=args.top_k,
            allow_paid=args.allow_paid_api,
            confirmation=args.paid_confirmation,
        )
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"Comparison written to: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
