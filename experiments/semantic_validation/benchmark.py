"""Real-world v4/v5 financial-fact validation benchmark.

Readiness is the default. ``--execute`` performs paid embedding and Responses
API calls, but it never writes production facts or Qdrant collections.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

from dotenv import load_dotenv
from openai import OpenAIError

from app.embeddings import (
    EmbeddingResponseError,
    EmbeddingServiceError,
    OpenAIEmbeddingProvider,
)
from app.fact_extraction import retrieve_fact_context, source_content_hash
from app.fact_store import default_facts_path, load_fact_records
from app.fact_validation_v5 import (
    OpenAISemanticFactExtractor,
    SemanticFactBatch,
    compare_validation_paths,
)
from app.financial_facts import FinancialConcept
from app.retrieval import RetrievalResult
from app.vector_store import QdrantVectorStore


TARGETS = (
    ("Airbus", 2024),
    ("Airbus", 2025),
    ("Safran", 2025),
    ("Vinci", 2025),
)
REPETITIONS = 3
RESULTS_ROOT = Path("data/experiments/semantic_validation")

# Standard API rates documented in the project and checked against current
# official model/credit ratios on 2026-10-20. Actual billing can vary by tier.
GENERATION_INPUT_USD_PER_MILLION = Decimal("2.00")
GENERATION_CACHED_INPUT_USD_PER_MILLION = Decimal("0.20")
GENERATION_CACHE_WRITE_USD_PER_MILLION = Decimal("2.50")
GENERATION_OUTPUT_USD_PER_MILLION = Decimal("12.00")
EMBEDDING_USD_PER_MILLION = Decimal("0.02")


class UsageTrackingEmbeddingProvider(OpenAIEmbeddingProvider):
    """Same embedding request as production, with benchmark-only usage totals."""

    def __init__(self) -> None:
        super().__init__()
        self.usage = {"input_tokens": 0, "total_tokens": 0, "requests": 0}

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        values = list(texts)
        if not values:
            return []
        if any(not value.strip() for value in values):
            raise ValueError("Embedding inputs must not be empty")
        try:
            response = self._client.embeddings.create(
                model=self.model_name,
                input=values,
                encoding_format="float",
                dimensions=self.dimensions,
            )
        except OpenAIError as exc:
            raise EmbeddingServiceError("The embedding provider request failed") from exc
        self.usage["requests"] += 1
        usage = getattr(response, "usage", None)
        self.usage["input_tokens"] += int(
            getattr(usage, "prompt_tokens", getattr(usage, "input_tokens", 0)) or 0
        )
        self.usage["total_tokens"] += int(getattr(usage, "total_tokens", 0) or 0)
        ordered = sorted(response.data, key=lambda item: item.index)
        if len(ordered) != len(values):
            raise EmbeddingResponseError("Unexpected embedding vector count")
        vectors = [list(item.embedding) for item in ordered]
        if any(len(vector) != self.dimensions for vector in vectors):
            raise EmbeddingResponseError("Unexpected embedding vector size")
        return vectors


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _facts_hashes() -> dict[str, str | None]:
    return {
        str(default_facts_path(company, year)): _sha256(default_facts_path(company, year))
        for company, year in TARGETS
    }


def readiness() -> dict[str, Any]:
    load_dotenv()
    store = QdrantVectorStore.from_environment()
    exists = store.client.collection_exists(store.collection_name)
    counts: dict[str, int] = {}
    if exists:
        from qdrant_client import models

        for company, year in TARGETS:
            company_key = company.casefold()
            counts[f"{company}:{year}"] = store.client.count(
                collection_name=store.collection_name,
                count_filter=models.Filter(must=[
                    models.FieldCondition(
                        key="company_key", match=models.MatchValue(value=company_key)
                    ),
                    models.FieldCondition(
                        key="reporting_year", match=models.MatchValue(value=year)
                    ),
                ]),
                exact=True,
            ).count
    return {
        "openai_key_present": bool(os.getenv("OPENAI_API_KEY")),
        "model": os.getenv("OPENAI_FACT_EXTRACTION_MODEL")
        or os.getenv("OPENAI_MODEL")
        or "gpt-5.6-terra",
        "qdrant_collection": store.collection_name,
        "qdrant_available": exists,
        "indexed_points_by_target": counts,
        "facts_files_present": {
            f"{company}:{year}": default_facts_path(company, year).exists()
            for company, year in TARGETS
        },
        "ready": bool(os.getenv("OPENAI_API_KEY"))
        and exists
        and all(count > 0 for count in counts.values()),
    }


def _records_for_concept(records, concept: FinancialConcept) -> list[dict[str, Any]]:
    return [
        {
            "verification_status": record.verification_status.value,
            "data_status": record.fact.status.value,
            "value": str(record.fact.value) if record.fact.value is not None else None,
            "currency": record.fact.currency,
            "scale": record.fact.scale.value if record.fact.scale else None,
            "issues": list(record.validation_issues),
            "provenance": [item.model_dump(mode="json") for item in record.fact.provenance],
        }
        for record in records
        if record.fact.concept == concept
    ]


def _candidate_payload(candidate) -> dict[str, Any]:
    return {
        "concept": candidate.concept.value,
        "reported_label": candidate.reported_label,
        "value_text": candidate.value_text,
        "normalized_value": candidate.normalized_value,
        "currency": candidate.currency,
        "scale": candidate.scale.value,
        "semantic_decision": candidate.semantic_decision.value,
        "semantic_explanation": candidate.semantic_explanation,
        "characteristics": candidate.characteristics.model_dump(mode="json"),
        "competing_measures": [item.model_dump(mode="json") for item in candidate.competing_measures],
        "column_mapping": candidate.column_mapping.model_dump(mode="json"),
        "evidence_spans": [item.model_dump(mode="json") for item in candidate.evidence_spans],
        "uncertainty_reason": candidate.uncertainty_reason,
    }


def _usage_cost(usage: dict[str, int]) -> Decimal:
    input_tokens = Decimal(usage.get("input_tokens", 0))
    cached = Decimal(usage.get("cached_input_tokens", 0))
    cache_write = Decimal(usage.get("cache_write_tokens", 0))
    output = Decimal(usage.get("output_tokens", 0))
    uncached = max(Decimal("0"), input_tokens - cached - cache_write)
    return (
        uncached * GENERATION_INPUT_USD_PER_MILLION
        + cached * GENERATION_CACHED_INPUT_USD_PER_MILLION
        + cache_write * GENERATION_CACHE_WRITE_USD_PER_MILLION
        + output * GENERATION_OUTPUT_USD_PER_MILLION
    ) / Decimal("1000000")


def _consistency(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for company, year in TARGETS:
        matching = [run for run in runs if run["company"] == company and run["year"] == year]
        for concept in FinancialConcept:
            signatures = []
            for run in matching:
                candidates = [item for item in run.get("candidates", []) if item["concept"] == concept.value]
                signatures.append(tuple(sorted(
                    (
                        item["normalized_value"],
                        item["semantic_decision"],
                        tuple(record["verification_status"] for record in item["v5_records"]),
                    )
                    for item in candidates
                )))
            if any(signatures):
                result.append({
                    "company": company,
                    "year": year,
                    "concept": concept.value,
                    "consistent_across_three_runs": len(set(signatures)) == 1,
                    "signatures": signatures,
                })
    return result


def run_benchmark() -> tuple[dict[str, Any], Path, Path]:
    ready = readiness()
    if not ready["ready"]:
        raise RuntimeError("Benchmark prerequisites are not ready")
    before_hashes = _facts_hashes()
    store = QdrantVectorStore.from_environment()
    before_points = store.client.get_collection(store.collection_name).points_count
    embeddings = UsageTrackingEmbeddingProvider()
    extractor = OpenAISemanticFactExtractor()
    runs: list[dict[str, Any]] = []
    retrievals: list[dict[str, Any]] = []

    for company, year in TARGETS:
        retrieval_started = perf_counter()
        chunks = retrieve_fact_context(company, year, embeddings, store, top_k=10)
        retrievals.append({
            "company": company,
            "year": year,
            "latency_seconds": perf_counter() - retrieval_started,
            "chunk_count": len(chunks),
            "chunk_ids": [chunk.chunk_id for chunk in chunks],
        })
        persisted = load_fact_records(default_facts_path(company, year))
        for repetition in range(1, REPETITIONS + 1):
            item: dict[str, Any] = {
                "company": company,
                "year": year,
                "repetition": repetition,
            }
            started = perf_counter()
            try:
                batch = extractor.extract(chunks, company=company, reporting_year=year)
                comparison = compare_validation_paths(
                    batch,
                    chunks,
                    company=company,
                    reporting_year=year,
                    extractor=extractor,
                    source_hash=source_content_hash(chunks),
                )
                item["latency_seconds"] = perf_counter() - started
                item["usage"] = extractor.last_usage
                item["estimated_generation_cost_usd"] = str(
                    _usage_cost(extractor.last_usage or {}).quantize(Decimal("0.000001"))
                )
                candidates = []
                for candidate in batch.candidates:
                    payload = _candidate_payload(candidate)
                    payload["v4_records"] = _records_for_concept(
                        comparison.old_records, candidate.concept
                    )
                    payload["v5_records"] = _records_for_concept(
                        comparison.new_records, candidate.concept
                    )
                    payload["persisted_baseline"] = _records_for_concept(
                        persisted, candidate.concept
                    )
                    candidates.append(payload)
                item["candidates"] = candidates
                item["missing_concepts"] = [
                    concept.value
                    for concept in FinancialConcept
                    if concept in {
                        FinancialConcept.REVENUE,
                        FinancialConcept.OPERATING_PROFIT,
                        FinancialConcept.NET_INCOME,
                        FinancialConcept.TOTAL_ASSETS,
                        FinancialConcept.TOTAL_EQUITY,
                        FinancialConcept.EQUITY_ATTRIBUTABLE_TO_OWNERS,
                    }
                    and not any(candidate.concept == concept for candidate in batch.candidates)
                ]
            except Exception as exc:
                item["latency_seconds"] = perf_counter() - started
                item["error"] = type(exc).__name__
                item["usage"] = extractor.last_usage
            runs.append(item)

    after_hashes = _facts_hashes()
    after_points = store.client.get_collection(store.collection_name).points_count
    generation_usage = {
        name: sum((run.get("usage") or {}).get(name, 0) for run in runs)
        for name in (
            "input_tokens",
            "cached_input_tokens",
            "cache_write_tokens",
            "output_tokens",
            "total_tokens",
        )
    }
    generation_cost = sum(
        (_usage_cost(run.get("usage") or {}) for run in runs), Decimal("0")
    )
    embedding_cost = (
        Decimal(embeddings.usage["input_tokens"])
        * EMBEDDING_USD_PER_MILLION
        / Decimal("1000000")
    )
    result = {
        "benchmark_version": "semantic-validator-real-world-v1",
        "created_at": datetime.now(UTC).isoformat(),
        "readiness": ready,
        "repetitions": REPETITIONS,
        "targets": [{"company": company, "year": year} for company, year in TARGETS],
        "retrievals": retrievals,
        "embedding_usage": embeddings.usage,
        "runs": runs,
        "consistency": _consistency(runs),
        "usage_summary": {
            "generation": generation_usage,
            "embedding": embeddings.usage,
            "estimated_generation_cost_usd": str(generation_cost.quantize(Decimal("0.000001"))),
            "estimated_embedding_cost_usd": str(embedding_cost.quantize(Decimal("0.000001"))),
            "estimated_total_cost_usd": str((generation_cost + embedding_cost).quantize(Decimal("0.000001"))),
            "pricing_note": "Standard-rate estimate; actual billing depends on account tier and cache accounting.",
        },
        "production_protection": {
            "facts_hashes_unchanged": before_hashes == after_hashes,
            "qdrant_point_count_before": before_points,
            "qdrant_point_count_after": after_points,
            "qdrant_point_count_unchanged": before_points == after_points,
        },
    }
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_ROOT / f"benchmark-{timestamp}.json"
    markdown_path = RESULTS_ROOT / f"benchmark-{timestamp}.md"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    markdown_path.write_text(_markdown_report(result), encoding="utf-8")
    return result, json_path, markdown_path


def _markdown_report(result: dict[str, Any]) -> str:
    lines = [
        "# FinAgent v4 vs v5 semantic-validation benchmark",
        "",
        f"Created: {result['created_at']}",
        f"Model: `{result['readiness']['model']}`",
        "",
        "| Company | Year | Run | Candidates | Missing | Error | Latency (s) |",
        "|---|---:|---:|---:|---|---|---:|",
    ]
    for run in result["runs"]:
        lines.append(
            f"| {run['company']} | {run['year']} | {run['repetition']} | "
            f"{len(run.get('candidates', []))} | {', '.join(run.get('missing_concepts', [])) or '-'} | "
            f"{run.get('error', '-')} | {run['latency_seconds']:.2f} |"
        )
    lines.extend(["", "## Per-candidate decisions", ""])
    for run in result["runs"]:
        lines.append(f"### {run['company']} {run['year']} — run {run['repetition']}")
        if run.get("error"):
            lines.append(f"Error: `{run['error']}`")
            continue
        for candidate in run["candidates"]:
            old = ", ".join(record["verification_status"] for record in candidate["v4_records"])
            new = ", ".join(record["verification_status"] for record in candidate["v5_records"])
            lines.append(
                f"- `{candidate['concept']}` = {candidate['value_text']} "
                f"({candidate['semantic_decision']}); v4: {old}; v5: {new}; "
                f"label: {candidate['reported_label']}"
            )
    lines.extend([
        "",
        "## Usage",
        "",
        "```json",
        json.dumps(result["usage_summary"], indent=2),
        "```",
        "",
        "## Production protection",
        "",
        "```json",
        json.dumps(result["production_protection"], indent=2),
        "```",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Run paid API calls")
    args = parser.parse_args()
    current = readiness()
    if not args.execute:
        print(json.dumps(current, indent=2))
        return
    result, json_path, markdown_path = run_benchmark()
    print(json.dumps({
        "runs": len(result["runs"]),
        "errors": sum("error" in run for run in result["runs"]),
        "usage_summary": result["usage_summary"],
        "production_protection": result["production_protection"],
        "json_report": str(json_path),
        "markdown_report": str(markdown_path),
    }, indent=2))


if __name__ == "__main__":
    main()
