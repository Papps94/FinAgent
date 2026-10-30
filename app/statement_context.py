"""Locate a financial statement with Qdrant and rebuild canonical context.

Vector search is used only as a locator.  Evidence always comes from the
read-only canonical ``pages.jsonl`` and ``chunks.jsonl`` artifacts.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from app.chunking import load_page_records
from app.embeddings import EmbeddingProvider
from app.indexing import load_chunks
from app.retrieval import RetrievalResult, retrieve_chunks
from app.statement_models import SourceLine, StatementContext, StatementType
from app.vector_store import QdrantVectorStore


@dataclass(frozen=True)
class StatementDocument:
    document_id: str
    company: str
    reporting_year: int
    document_type: str
    source_filename: str
    pages_path: Path
    chunks_path: Path
    document_content_sha256: str


Retriever = Callable[..., list[RetrievalResult]]


_STATEMENT_TERMS: dict[StatementType, tuple[str, ...]] = {
    StatementType.CONSOLIDATED_INCOME_STATEMENT: ("income statement",),
    StatementType.CONSOLIDATED_BALANCE_SHEET: (
        "consolidated balance sheet",
        "consolidated statement of financial position",
    ),
    StatementType.CONSOLIDATED_CASH_FLOW_STATEMENT: (
        "consolidated statement of cash flows",
        "consolidated cash flow statement",
    ),
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_sha256(document: StatementDocument) -> str:
    digest = hashlib.sha256()
    for path in (document.pages_path, document.chunks_path):
        digest.update(path.name.encode("utf-8"))
        digest.update(file_sha256(path).encode("ascii"))
    return digest.hexdigest()


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def _income_heading(window: str) -> bool:
    normalized = _normalize(window)
    return "income statement" in normalized and (
        "consolidated" in normalized or "group consolidated" in normalized
    )


def _next_statement_heading(window: str) -> bool:
    normalized = _normalize(window)
    return any(
        marker in normalized
        for marker in (
            "statement of comprehensive income",
            "comprehensive income statement",
            "statement of financial position",
            "consolidated balance sheet",
            "cash flow statement",
            "statement of cash flows",
        )
    )


def _flatten_pages(page_records: Sequence[dict]) -> list[tuple[int, int, str]]:
    lines: list[tuple[int, int, str]] = []
    for record in sorted(page_records, key=lambda item: int(item["page_number"])):
        page_number = int(record["page_number"])
        for line_number, text in enumerate(str(record.get("text") or "").splitlines(), 1):
            if text.strip():
                lines.append((page_number, line_number, text.rstrip()))
    return lines


def _heading_candidates(
    lines: Sequence[tuple[int, int, str]],
    statement_type: StatementType = StatementType.CONSOLIDATED_INCOME_STATEMENT,
) -> list[int]:
    candidates: list[int] = []
    for index in range(len(lines)):
        heading_text = lines[index][2].strip()
        if len(heading_text.split()) > 20:
            continue
        start = max(0, index - 7)
        window = "\n".join(item[2] for item in lines[start : index + 1])
        normalized = _normalize(heading_text)
        if statement_type == StatementType.CONSOLIDATED_INCOME_STATEMENT:
            matching = "income statement" in normalized and _income_heading(window)
        else:
            matching = any(term in normalized for term in _STATEMENT_TERMS[statement_type])
        if matching:
            candidates.append(index)
    return candidates


def _choose_heading(
    candidates: Sequence[int],
    lines: Sequence[tuple[int, int, str]],
    locator_pages: set[int],
) -> int:
    if not candidates:
        raise ValueError("No consolidated statement heading was found")

    def statement_likelihood(index: int) -> tuple[int, int, int, int]:
        candidate_page = lines[index][0]
        nearby = [
            item
            for item in lines[index : min(len(lines), index + 120)]
            if item[0] == candidate_page
        ]
        text = "\n".join(item[2] for item in nearby)
        normalized = _normalize(text)
        numeric_rows = sum(
            1
            for _, _, line in nearby
            if len(re.findall(r"(?<!\d)\(?-?\d[\d,.]*\)?(?!\d)", line)) >= 2
        )
        unit_and_year = int(
            ("million" in normalized or "thousand" in normalized)
            and len(re.findall(r"(?<!\d)(?:19|20|21)\d{2}(?!\d)", text)) >= 2
        )
        immediate_next_statement = int(
            any(_next_statement_heading(item[2]) for item in nearby[1:5])
        )
        contents_like = int(
            "financial statements" in _normalize(lines[index][2])
            and numeric_rows < 3
        )
        return (unit_and_year, numeric_rows, -immediate_next_statement, -contents_like)

    return max(
        candidates,
        key=lambda index: (
            *statement_likelihood(index),
            -(
                min(abs(lines[index][0] - page) for page in locator_pages)
                if locator_pages
                else 0
            ),
            -index,
        ),
    )


def _statement_end(
    lines: Sequence[tuple[int, int, str]],
    start: int,
    statement_type: StatementType = StatementType.CONSOLIDATED_INCOME_STATEMENT,
) -> int:
    for index in range(start + 4, len(lines)):
        current = lines[index][2]
        normalized = _normalize(current)
        if statement_type == StatementType.CONSOLIDATED_INCOME_STATEMENT:
            boundary = _next_statement_heading(current)
        else:
            boundary = (
                any(
                    term in normalized
                    for other_type, terms in _STATEMENT_TERMS.items()
                    if other_type != statement_type
                    for term in terms
                )
                or "statement of comprehensive income" in normalized
                or "statement of changes in" in normalized
                or "notes to the group consolidated financial statements" in normalized
                or "notes to the consolidated financial statements" in normalized
            )
        if boundary and len(current.split()) < 22:
            return index
    return len(lines)


def _chunk_for_line(chunks: Sequence[dict], page: int, line: int) -> str | None:
    matches: list[tuple[int, str]] = []
    for chunk in chunks:
        for span in chunk.get("source_spans", []):
            if (
                int(span.get("page_number", -1)) == page
                and int(span.get("line_start", -1)) <= line
                and int(span.get("line_end", -1)) >= line
            ):
                matches.append((int(chunk["chunk_index"]), str(chunk["chunk_id"])))
                break
    return min(matches)[1] if matches else None


def reconstruct_income_statement_context(
    document: StatementDocument,
    locator_results: Sequence[RetrievalResult],
    *,
    statement_type: StatementType = StatementType.CONSOLIDATED_INCOME_STATEMENT,
) -> StatementContext:
    """Reconstruct the located statement from canonical artifacts."""

    matching_results = [
        result
        for result in locator_results
        if result.company.casefold() == document.company.casefold()
        and result.reporting_year == document.reporting_year
        and result.source_filename == document.source_filename
    ]
    if not matching_results:
        raise ValueError("Qdrant returned no locator result for the requested document")

    pages = load_page_records(document.pages_path)
    chunks = [
        chunk
        for chunk in load_chunks(document.chunks_path)
        if str(chunk["company"]).casefold() == document.company.casefold()
        and int(chunk["reporting_year"]) == document.reporting_year
        and str(chunk["source_filename"]) == document.source_filename
    ]
    if not chunks:
        raise ValueError("Canonical chunks do not match the requested document")

    flattened = _flatten_pages(pages)
    locator_pages = {
        page for result in matching_results for page in result.page_numbers
    }
    candidates = _heading_candidates(flattened, statement_type)
    heading_index = _choose_heading(candidates, flattened, locator_pages)
    if statement_type != StatementType.CONSOLIDATED_INCOME_STATEMENT:
        chosen_page = flattened[heading_index][0]
        for earlier in candidates:
            earlier_page = flattened[earlier][0]
            if earlier_page != chosen_page - 1:
                continue
            page_lines = [line for page, _, line in flattened[earlier:]
                          if page == earlier_page]
            numeric_rows = sum(len(re.findall(r"(?<!\d)\(?-?\d[\d,.]*\)?(?!\d)", line)) >= 2
                               for line in page_lines)
            if numeric_rows >= 3:
                heading_index = earlier
                break
    start = heading_index
    while (statement_type == StatementType.CONSOLIDATED_INCOME_STATEMENT and
        start > 0
        and heading_index - start < 8
        and flattened[start - 1][0] == flattened[heading_index][0]
    ):
        start -= 1
    end = _statement_end(flattened, heading_index, statement_type)
    selected = flattened[start:end]
    if len(selected) < 3:
        raise ValueError("Located financial statement context is unexpectedly short")

    source_lines = tuple(
        SourceLine(
            line_id=f"p{page:04d}-l{line_number:04d}",
            page_number=page,
            page_line_number=line_number,
            chunk_id=_chunk_for_line(chunks, page, line_number),
            text=text,
        )
        for page, line_number, text in selected
    )
    source_payload = [line.model_dump(mode="json") for line in source_lines]
    source_hash = hashlib.sha256(
        json.dumps(
            source_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return StatementContext(
        document_id=document.document_id,
        document_content_sha256=document.document_content_sha256,
        artifact_sha256=artifact_sha256(document),
        company=document.company,
        reporting_year=document.reporting_year,
        document_type=document.document_type,
        source_filename=document.source_filename,
        statement_type=statement_type,
        page_start=min(line.page_number for line in source_lines),
        page_end=max(line.page_number for line in source_lines),
        source_sha256=source_hash,
        source_lines=source_lines,
    )


def discover_income_statement_context(
    document: StatementDocument,
    embedding_provider: EmbeddingProvider,
    vector_store: QdrantVectorStore,
    *,
    top_k: int = 5,
    retriever: Retriever = retrieve_chunks,
    statement_type: StatementType = StatementType.CONSOLIDATED_INCOME_STATEMENT,
) -> StatementContext:
    """Locate the primary statement in Qdrant, then use canonical source text."""

    subject = {
        StatementType.CONSOLIDATED_INCOME_STATEMENT: "income statement financial statements",
        StatementType.CONSOLIDATED_BALANCE_SHEET: "balance sheet statement of financial position assets equity liabilities",
        StatementType.CONSOLIDATED_CASH_FLOW_STATEMENT: "statement of cash flows operating investing financing activities",
    }[statement_type]
    query = f"{document.company} {document.reporting_year} primary group consolidated {subject}"
    results = retriever(
        query,
        embedding_provider,
        vector_store,
        top_k=top_k,
        company=document.company,
        reporting_year=document.reporting_year,
        document_type=document.document_type,
    )
    return reconstruct_income_statement_context(
        document, results, statement_type=statement_type
    )
