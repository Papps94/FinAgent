"""Focused tests for page-level PDF ingestion."""

import json
from pathlib import Path

import pytest

from app import ingestion


class FakePage:
    def __init__(self, text: str | None) -> None:
        self.text = text

    def extract_text(self) -> str | None:
        return self.text


class FakePdf:
    def __init__(self, page_texts: list[str | None]) -> None:
        self.pages = [FakePage(text) for text in page_texts]

    def __enter__(self):
        return self

    def __exit__(self, exception_type, exception, traceback) -> None:
        return None


def test_extract_pdf_pages_preserves_order_metadata_and_empty_pages(
    tmp_path: Path, monkeypatch
) -> None:
    pdf_path = tmp_path / "sample_report.pdf"
    pdf_path.write_bytes(b"test fixture placeholder")
    monkeypatch.setattr(
        ingestion.pdfplumber,
        "open",
        lambda path: FakePdf(["First page", None, "Third page"]),
    )

    records = ingestion.extract_pdf_pages(
        pdf_path=pdf_path,
        company="Airbus",
        reporting_year=2025,
        document_type="FY financial report",
    )

    assert [record["page_number"] for record in records] == [1, 2, 3]
    assert [record["text"] for record in records] == [
        "First page",
        "",
        "Third page",
    ]
    assert records[0] == {
        "company": "Airbus",
        "reporting_year": 2025,
        "document_type": "FY financial report",
        "source_filename": "sample_report.pdf",
        "page_number": 1,
        "text": "First page",
    }


def test_write_pages_jsonl_uses_utf8_and_one_record_per_line(tmp_path: Path) -> None:
    output_path = tmp_path / "nested" / "pages.jsonl"
    records = [
        {"page_number": 1, "text": "Résultat net"},
        {"page_number": 2, "text": ""},
    ]

    ingestion.write_pages_jsonl(records, output_path)

    lines = output_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert [json.loads(line) for line in lines] == records
    assert "Résultat net" in output_path.read_text(encoding="utf-8")


def test_extract_pdf_pages_rejects_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="PDF file not found"):
        ingestion.extract_pdf_pages(
            pdf_path=tmp_path / "missing.pdf",
            company="Airbus",
            reporting_year=2025,
            document_type="FY financial report",
        )


@pytest.mark.parametrize(
    ("company", "reporting_year", "filename"),
    [
        ("Airbus", 2024, "airbus_2024.pdf"),
        ("Safran", 2025, "safran_2025.pdf"),
    ],
)
def test_extract_pdf_pages_supports_multiple_companies_and_years(
    tmp_path: Path,
    monkeypatch,
    company: str,
    reporting_year: int,
    filename: str,
) -> None:
    pdf_path = tmp_path / filename
    pdf_path.write_bytes(b"synthetic fixture")
    monkeypatch.setattr(
        ingestion.pdfplumber,
        "open",
        lambda path: FakePdf(["Synthetic financial report page"]),
    )

    records = ingestion.extract_pdf_pages(
        pdf_path=pdf_path,
        company=company,
        reporting_year=reporting_year,
        document_type="FY financial report",
    )

    assert records[0]["company"] == company
    assert records[0]["reporting_year"] == reporting_year
    assert records[0]["source_filename"] == filename
