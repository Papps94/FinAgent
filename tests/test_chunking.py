"""Tests for deterministic, structure-aware financial document chunking."""

import json
from pathlib import Path

from app.chunking import (
    ChunkingConfig,
    build_structural_blocks,
    chunk_page_records,
    is_table_line,
    write_chunks_jsonl,
)


def page(
    page_number: int,
    text: str,
    *,
    company: str = "Example Corp",
    reporting_year: int = 2025,
    source_filename: str = "example_2025.pdf",
) -> dict:
    return {
        "company": company,
        "reporting_year": reporting_year,
        "document_type": "Annual financial report",
        "source_filename": source_filename,
        "page_number": page_number,
        "text": text,
    }


def small_config() -> ChunkingConfig:
    return ChunkingConfig(
        target_tokens=60,
        soft_tokens=80,
        hard_tokens=110,
        overlap_tokens=12,
    )


def test_multiple_sections_on_one_page_are_separate_chunks() -> None:
    records = [
        page(
            1,
            "1. Revenue\n"
            "Revenue increased because deliveries rose during the year.\n"
            "2. Operating Profit\n"
            "Operating profit improved because costs decreased during the year.",
        )
    ]

    chunks = chunk_page_records(records, config=small_config())

    assert len(chunks) == 2
    assert chunks[0]["section_path"][-1] == "1. Revenue"
    assert chunks[1]["section_path"][-1] == "2. Operating Profit"
    assert "Revenue increased" in chunks[0]["text"]
    assert "Operating profit improved" in chunks[1]["text"]


def test_paragraph_continues_across_pages_with_provenance() -> None:
    records = [
        page(1, "3. Risk Management\nThe Company intends to"),
        page(2, "manage currency risk through hedging instruments."),
    ]

    chunks = chunk_page_records(records, config=small_config())

    assert len(chunks) == 1
    assert "intends to manage currency risk" in chunks[0]["text"]
    assert chunks[0]["page_numbers"] == [1, 2]
    assert chunks[0]["page_start"] == 1
    assert chunks[0]["page_end"] == 2
    assert {span["page_number"] for span in chunks[0]["source_spans"]} == {1, 2}


def test_financial_table_stays_with_heading_and_rows() -> None:
    records = [
        page(
            1,
            "4. Revenue by Geography\n"
            "(In € million) 2025 2024\n"
            "Europe 29,960 27,804\n"
            "Asia-Pacific 20,534 17,769\n"
            "Total 50,494 45,573\n"
            "(1) Values are based on customer location.",
        )
    ]

    chunks = chunk_page_records(records, config=small_config())

    combined = "\n".join(chunk["text"] for chunk in chunks)
    assert all(chunk["content_type"] == "table" for chunk in chunks)
    assert chunks[0]["text"].startswith("4. Revenue by Geography")
    assert "Europe 29,960 27,804" in combined
    assert "(1) Values are based on customer location." in combined


def test_numeric_financial_narrative_is_not_a_table_line() -> None:
    narrative_lines = [
        "Revenue increased to 73,420 from 69,230 during the year.",
        "Revenue was 100 in 2025 and 90 in 2024.",
        (
            "As of 31 December 2025, trade receivables amounting to 188 million "
            "will mature after more than one year."
        ),
    ]

    assert all(not is_table_line(line) for line in narrative_lines)

    chunks = chunk_page_records(
        [page(1, "1. Revenue\n" + narrative_lines[0])],
        config=small_config(),
    )
    assert chunks[0]["content_type"] == "narrative"


def test_genuine_numeric_rows_remain_table_lines() -> None:
    table_lines = [
        "2025 2024",
        "Europe 29,960 27,804",
        "Total 50,494 45,573",
        "100.00 100.00 Airbus S.A.S. Toulouse (France)",
        "EMTN 10 years 1,250 1,117 1,103 June 2020 1.63% 1.74% June 2030",
    ]

    assert all(is_table_line(line) for line in table_lines)


def test_ambiguous_flattened_rows_use_neighboring_table_evidence() -> None:
    records = [
        page(
            1,
            "Accounting standards\n"
            "Annual Improvements Volume 11 1 January 2026 Endorsed\n"
            "IFRS 18: Presentation and Disclosure 1 January 2027 Not yet endorsed\n"
            "IFRS 19: Subsidiaries without Accountability 1 January 2027 Not yet endorsed",
        )
    ]

    blocks = build_structural_blocks(records)

    assert len(blocks) == 1
    assert blocks[0].kind == "table"
    assert "IFRS 18" in blocks[0].text
    assert "IFRS 19" in blocks[0].text


def test_oversized_content_is_split_and_never_exceeds_hard_limit() -> None:
    sentences = [
        f"Sentence {number} explains a material financial movement in sufficient detail."
        for number in range(1, 50)
    ]
    records = [page(1, "5. Detailed Note\n" + " ".join(sentences))]

    chunks = chunk_page_records(records, config=small_config())

    assert len(chunks) > 1
    assert all(chunk["token_count"] <= 110 for chunk in chunks)
    assert all(chunk["text"].strip() for chunk in chunks)


def test_chunking_is_deterministic() -> None:
    records = [
        page(1, "1. Revenue\nRevenue was 100 in 2025 and 90 in 2024."),
        page(2, "2. Costs\nCosts were 75 in 2025 and 70 in 2024."),
    ]

    first = chunk_page_records(records, config=small_config())
    second = chunk_page_records(records, config=small_config())

    assert first == second


def test_chunk_ids_and_metadata_distinguish_company_and_year() -> None:
    documents = [
        page(
            1,
            "1. Revenue\nAirbus revenue increased.",
            company="Airbus",
            reporting_year=2024,
            source_filename="airbus-2024.pdf",
        ),
        page(
            1,
            "1. Revenue\nAirbus revenue increased.",
            company="Airbus",
            reporting_year=2025,
            source_filename="airbus-2025.pdf",
        ),
        page(
            1,
            "1. Revenue\nSafran revenue increased.",
            company="Safran",
            reporting_year=2025,
            source_filename="safran-2025.pdf",
        ),
    ]

    chunks = [
        chunk_page_records([record], config=small_config())[0]
        for record in documents
    ]

    assert len({chunk["chunk_id"] for chunk in chunks}) == 3
    assert [(chunk["company"], chunk["reporting_year"]) for chunk in chunks] == [
        ("Airbus", 2024),
        ("Airbus", 2025),
        ("Safran", 2025),
    ]


def test_table_year_is_not_promoted_to_a_section_heading() -> None:
    records = [
        page(
            1,
            "Debt maturities\n"
            "2032 and after 1,200 1,050\n"
            "Total 1,200 1,050",
        )
    ]

    blocks = build_structural_blocks(records)

    assert all(block.kind != "heading" for block in blocks)


def test_wrapped_heading_is_kept_with_its_continuation() -> None:
    records = [
        page(
            1,
            "4.5 Capital Structure and Financial\n"
            "Instruments\n"
            "The Company manages its capital conservatively.",
        )
    ]

    chunks = chunk_page_records(records, config=small_config())

    assert len(chunks) == 1
    assert chunks[0]["section_path"] == [
        "4.5. Capital Structure and Financial Instruments"
    ]
    assert "Financial\nInstruments" in chunks[0]["text"]


def test_financial_statements_sentence_is_not_a_heading() -> None:
    records = [
        page(
            1,
            "6. Auditor Report\n"
            "Financial statements are prepared under IFRS.\n"
            "The auditor reviewed the complete report.",
        )
    ]

    blocks = build_structural_blocks(records)

    headings = [block.text for block in blocks if block.kind == "heading"]
    assert headings == ["6. Auditor Report"]


def test_financial_note_hierarchy_is_preserved() -> None:
    records = [
        page(
            1,
            "2.\n"
            "Notes to the IFRS Consolidated Financial Statements\n"
            "2.4. Airbus Performance\n"
            "12. Revenue and Gross Margin\n"
            "Revenue increased during the year.\n"
            "2.7. Capital Structure and Financial Instruments\n"
            "37. Financial Instruments\n"
            "37.1 Financial Risk Management\n"
            "The Company manages currency risk.",
        )
    ]

    chunks = chunk_page_records(records, config=small_config())

    revenue_chunk = next(chunk for chunk in chunks if "Revenue increased" in chunk["text"])
    risk_chunk = next(chunk for chunk in chunks if "currency risk" in chunk["text"])
    assert revenue_chunk["section_path"] == [
        "2. Notes to the IFRS Consolidated Financial Statements",
        "2.4. Airbus Performance",
        "12. Revenue and Gross Margin",
    ]
    assert risk_chunk["section_path"] == [
        "2. Notes to the IFRS Consolidated Financial Statements",
        "2.7. Capital Structure and Financial Instruments",
        "37. Financial Instruments",
        "37.1. Financial Risk Management",
    ]


def test_numeric_narrative_does_not_swallow_following_headings() -> None:
    records = [
        page(
            1,
            "The backlog will convert into revenue during 2026.\n"
            "2.4. Airbus Performance\n"
            "12. Revenue and Gross Margin\n"
            "Revenue increased to 73,420 from 69,230 during the year.\n"
            "(In € million) 2025 2024\n"
            "Europe 29,960 27,804",
        )
    ]

    chunks = chunk_page_records(records, config=small_config())

    revenue_chunk = next(chunk for chunk in chunks if "Revenue increased" in chunk["text"])
    assert revenue_chunk["section_path"][-2:] == [
        "2.4. Airbus Performance",
        "12. Revenue and Gross Margin",
    ]


def test_date_header_is_not_a_numbered_section_heading() -> None:
    records = [
        page(
            1,
            "36.1. Cash and Cash Equivalents\n"
            "Cash is composed of the following elements:\n"
            "31 December\n"
            "(In € million) 2025 2024\n"
            "Cash 14,128 15,003",
        )
    ]

    chunks = chunk_page_records(records, config=small_config())

    assert all(
        chunk["section_path"] == ["36.1. Cash and Cash Equivalents"]
        for chunk in chunks
    )
    assert "Cash 14,128 15,003" in "\n".join(chunk["text"] for chunk in chunks)


def test_jsonl_output_has_one_non_empty_record_per_line(tmp_path: Path) -> None:
    chunks = chunk_page_records(
        [page(1, "1. Revenue\nRevenue increased during 2025.")],
        config=small_config(),
    )
    output_path = tmp_path / "nested" / "chunks.jsonl"

    write_chunks_jsonl(chunks, output_path)

    lines = output_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(chunks)
    assert all(json.loads(line)["text"].strip() for line in lines)
