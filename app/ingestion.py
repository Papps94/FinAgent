"""Extract page-level text and metadata from a PDF document."""

import argparse
import json
from pathlib import Path
from typing import Iterable

import pdfplumber


def extract_pdf_pages(
    pdf_path: Path,
    company: str,
    reporting_year: int,
    document_type: str,
) -> list[dict]:
    """Extract every PDF page in order, including pages without text."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    records = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            records.append(
                {
                    "company": company,
                    "reporting_year": reporting_year,
                    "document_type": document_type,
                    "source_filename": pdf_path.name,
                    "page_number": page_number,
                    "text": page.extract_text() or "",
                }
            )

    return records


def write_pages_jsonl(records: Iterable[dict], output_path: Path) -> None:
    """Write page records as UTF-8 JSON Lines."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", newline="\n") as output_file:
        for record in records:
            json.dump(record, output_file, ensure_ascii=False)
            output_file.write("\n")


def ingest_pdf(
    pdf_path: Path,
    output_path: Path,
    company: str,
    reporting_year: int,
    document_type: str,
) -> list[dict]:
    """Extract a PDF and write its page records to a JSONL file."""
    records = extract_pdf_pages(
        pdf_path=pdf_path,
        company=company,
        reporting_year=reporting_year,
        document_type=document_type,
    )
    write_pages_jsonl(records, output_path)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract page-level text from a PDF.")
    parser.add_argument("pdf_path", type=Path)
    parser.add_argument("output_path", type=Path)
    parser.add_argument("--company", required=True)
    parser.add_argument("--reporting-year", required=True, type=int)
    parser.add_argument("--document-type", required=True)
    args = parser.parse_args()

    records = ingest_pdf(
        pdf_path=args.pdf_path,
        output_path=args.output_path,
        company=args.company,
        reporting_year=args.reporting_year,
        document_type=args.document_type,
    )
    empty_pages = sum(not record["text"].strip() for record in records)
    print(f"Extracted {len(records)} pages ({empty_pages} empty).")
    print(f"Output: {args.output_path}")


if __name__ == "__main__":
    main()
