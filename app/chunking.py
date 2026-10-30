"""Deterministic, structure-aware chunking for page-level financial text."""

import argparse
import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Iterable

REQUIRED_PAGE_FIELDS = {
    "company",
    "reporting_year",
    "document_type",
    "source_filename",
    "page_number",
    "text",
}

logger = logging.getLogger(__name__)


class _Utf8ByteEncoding:
    """Conservative tokenizer used only when the native tokenizer cannot load.

    A model token cannot represent less than one source byte, so counting UTF-8
    bytes is an upper bound on the corresponding BPE token count. This produces
    smaller chunks but continues to enforce the configured hard token ceiling.
    """

    @staticmethod
    def encode(text: str, *, disallowed_special=()) -> list[int]:
        del disallowed_special
        return list(text.encode("utf-8"))

    @staticmethod
    def decode(tokens: list[int]) -> str:
        return bytes(tokens).decode("utf-8", errors="ignore")


def _load_encoding(encoding_name: str):
    requested = os.getenv("FINAGENT_TOKENIZER_BACKEND", "auto").strip().casefold()
    if requested not in {"auto", "tiktoken", "utf8_bytes"}:
        raise ValueError(
            "FINAGENT_TOKENIZER_BACKEND must be auto, tiktoken, or utf8_bytes"
        )
    if requested == "utf8_bytes":
        logger.warning("Using conservative UTF-8 byte tokenization by configuration")
        return _Utf8ByteEncoding(), "utf8_bytes"
    try:
        # Keep the native extension out of the FastAPI import path. On managed
        # Windows hosts, application control may permit Python but block this DLL.
        import tiktoken

        return tiktoken.get_encoding(encoding_name), "tiktoken"
    except (ImportError, OSError) as exc:
        if requested == "tiktoken":
            raise RuntimeError(
                "The requested tiktoken backend could not load its native extension"
            ) from exc
        logger.warning(
            "Native tiktoken is unavailable (%s); using conservative UTF-8 byte "
            "tokenization. Existing chunk artifacts are not changed.",
            type(exc).__name__,
        )
        return _Utf8ByteEncoding(), "utf8_bytes"


@dataclass(frozen=True)
class ChunkingConfig:
    target_tokens: int = 600
    soft_tokens: int = 700
    hard_tokens: int = 900
    overlap_tokens: int = 80
    encoding_name: str = "cl100k_base"

    def __post_init__(self) -> None:
        if not 0 < self.target_tokens <= self.soft_tokens <= self.hard_tokens:
            raise ValueError("Token limits must satisfy 0 < target <= soft <= hard")
        if not 0 <= self.overlap_tokens < self.hard_tokens:
            raise ValueError("Overlap must be non-negative and below the hard limit")


class TokenCounter:
    """Count and split text with a deterministic local tokenizer."""

    def __init__(self, encoding_name: str) -> None:
        self.encoding_name = encoding_name
        self.encoding, self.backend = _load_encoding(encoding_name)

    def count(self, text: str) -> int:
        return len(self.encoding.encode(text, disallowed_special=()))

    def split_tokens(self, text: str, maximum: int) -> list[str]:
        if maximum <= 0:
            raise ValueError("maximum must be positive")
        if self.backend == "utf8_bytes":
            return self._split_utf8_bytes(text, maximum)
        tokens = self.encoding.encode(text, disallowed_special=())
        return [
            self.encoding.decode(tokens[index : index + maximum]).strip()
            for index in range(0, len(tokens), maximum)
            if tokens[index : index + maximum]
        ]

    @staticmethod
    def _split_utf8_bytes(text: str, maximum: int) -> list[str]:
        pieces: list[str] = []
        current: list[str] = []
        current_bytes = 0
        for character in text:
            size = len(character.encode("utf-8"))
            if current and current_bytes + size > maximum:
                piece = "".join(current).strip()
                if piece:
                    pieces.append(piece)
                current = []
                current_bytes = 0
            current.append(character)
            current_bytes += size
        piece = "".join(current).strip()
        if piece:
            pieces.append(piece)
        return pieces


@dataclass(frozen=True)
class SourceLine:
    page_number: int
    line_number: int
    text: str


@dataclass
class Block:
    kind: str
    lines: list[SourceLine]
    section_path: tuple[str, ...] = ()
    text_override: str | None = None

    @property
    def text(self) -> str:
        if self.text_override is not None:
            return self.text_override.strip()
        separator = " " if self.kind == "narrative" else "\n"
        return separator.join(line.text.strip() for line in self.lines).strip()


def load_page_records(path: Path) -> list[dict]:
    """Load and validate ordered page records from UTF-8 JSONL."""
    records = []
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            missing = REQUIRED_PAGE_FIELDS - record.keys()
            if missing:
                raise ValueError(
                    f"Page record {line_number} is missing fields: {sorted(missing)}"
                )
            records.append(record)

    if not records:
        raise ValueError("The page JSONL file contains no records")

    page_numbers = [record["page_number"] for record in records]
    if page_numbers != sorted(page_numbers) or len(page_numbers) != len(set(page_numbers)):
        raise ValueError("Page numbers must be unique and ordered")

    metadata_fields = (
        "company",
        "reporting_year",
        "document_type",
        "source_filename",
    )
    first = records[0]
    for record in records[1:]:
        if any(record[field] != first[field] for field in metadata_fields):
            raise ValueError("Document metadata must be consistent across page records")

    return records


def _marginal_signature(text: str) -> str:
    normalized = re.sub(r"\d+", "#", text.strip().lower())
    return re.sub(r"\s+", " ", normalized)


def detect_repeated_marginal_signatures(records: list[dict]) -> set[str]:
    """Find generic repeated headers and footers near page edges."""
    signature_pages: dict[str, set[int]] = {}
    for record in records:
        lines = [line.strip() for line in record["text"].splitlines() if line.strip()]
        marginal_lines = lines[:2] + lines[-2:]
        for line in marginal_lines:
            signature = _marginal_signature(line)
            signature_pages.setdefault(signature, set()).add(record["page_number"])

    minimum_pages = max(3, round(len(records) * 0.10))
    return {
        signature
        for signature, pages in signature_pages.items()
        if len(pages) >= minimum_pages
    }


def build_source_lines(records: list[dict]) -> list[SourceLine]:
    """Create an ordered line stream while removing repeated page furniture."""
    repeated = detect_repeated_marginal_signatures(records)
    source_lines = []

    for record in records:
        raw_lines = record["text"].splitlines()
        non_empty_indexes = [
            index for index, line in enumerate(raw_lines) if line.strip()
        ]
        marginal_indexes = set(non_empty_indexes[:2] + non_empty_indexes[-2:])

        for index, raw_line in enumerate(raw_lines, start=1):
            text = raw_line.strip()
            if not text:
                continue
            zero_based_index = index - 1
            if (
                zero_based_index in marginal_indexes
                and _marginal_signature(text) in repeated
            ):
                continue
            source_lines.append(
                SourceLine(
                    page_number=record["page_number"],
                    line_number=index,
                    text=text,
                )
            )

    return source_lines


def _numeric_cell_count(text: str) -> int:
    return len(
        re.findall(r"(?<!\w)[(+-]?\d[\d,.]*(?:\)|%|x)?(?!\w)", text)
    )


_NUMERIC_CELL_PATTERN = re.compile(
    r"(?<!\w)[(+-]?\d[\d,.]*(?:\)|%|x)?(?!\w)"
)
_ALPHA_WORD_PATTERN = re.compile(r"[A-Za-z][A-Za-z'-]*")
_NARRATIVE_VERB_PATTERN = re.compile(
    r"\b(?:is|are|was|were|has|have|had|will|would|amounts?|amounted|"
    r"increases?|increased|decreases?|decreased|grew|rose|fell|"
    r"represents?|represented|reflects?|reflected|compares?|compared|"
    r"includes?|included|comprises?|comprised|consists?|consisted|"
    r"expects?|expected|recognises?|recognised|recognizes?|recognized|"
    r"reports?|reported|reaches?|reached|records?|recorded|"
    r"matures?|matured|expires?|expired|authorises?|authorised|"
    r"authorizes?|authorized|provides?|provided|pays?|paid|"
    r"receives?|received|acquires?|acquired|sells?|sold|ends?|ended|"
    r"prepares?|prepared|implements?|implemented|accounts?|accounted|"
    r"allocates?|allocated|measures?|measured|classifies?|classified|"
    r"translates?|translated|uses?|used|impacts?|impacted|drives?|driven|"
    r"bases?|based|performs?|performed|approves?|approved|signs?|signed|"
    r"grants?|granted|vests?|vested|exercises?|exercised|converts?|converted|"
    r"settles?|settled|calculates?|calculated|determines?|determined|"
    r"assesses?|assessed|estimates?|estimated|holds?|held|makes?|made|"
    r"occurs?|occurred|completes?|completed|announces?|announced|"
    r"launches?|launched|continues?|continued|joins?|joined|accrues?|accrued|"
    r"asserts?|asserted|violates?|violated|agrees?|agreed|discloses?|disclosed)\b",
    re.I,
)


def _looks_like_numeric_narrative(text: str) -> bool:
    """Return True when numbers are embedded in sentence-like prose."""
    words = _ALPHA_WORD_PATTERN.findall(text)
    numbers = list(_NUMERIC_CELL_PATTERN.finditer(text))
    if len(words) < 5 or len(numbers) < 2:
        return False
    if not _NARRATIVE_VERB_PATTERN.search(text):
        return False

    words_after_first_number = _ALPHA_WORD_PATTERN.findall(
        text[numbers[0].end() :]
    )
    return bool(re.search(r"[.!?;:]\s*$", text)) or len(words_after_first_number) >= 2


def _has_numeric_table_layout(text: str) -> bool:
    """Identify numeric values arranged like cells rather than prose."""
    numbers = list(_NUMERIC_CELL_PATTERN.finditer(text))
    if len(numbers) < 2 or _looks_like_numeric_narrative(text):
        return False
    if re.search(r"[.!?;:]\s*$", text):
        return False

    words = _ALPHA_WORD_PATTERN.findall(text)
    words_before_first = _ALPHA_WORD_PATTERN.findall(text[: numbers[0].start()])
    words_after_first = _ALPHA_WORD_PATTERN.findall(text[numbers[0].end() :])
    words_after_last = _ALPHA_WORD_PATTERN.findall(text[numbers[-1].end() :])

    # Most financial rows have a textual label followed by two or more values.
    if len(words_after_last) <= 1 and len(words_after_first) <= 3:
        return True

    # Some flattened tables, such as ownership schedules, place values first.
    if not words_before_first:
        first_word = _ALPHA_WORD_PATTERN.search(text)
        if first_word and numbers[1].end() <= first_word.start():
            return True

    # Dense rows such as bond schedules can interleave dates, rates and labels.
    cell_density = len(numbers) / max(1, len(numbers) + len(words))
    return (
        len(numbers) >= 3
        and cell_density >= 0.30
    )


def is_table_line(text: str) -> bool:
    """Identify lines that are likely table headers or rows."""
    stripped = text.strip()
    if re.match(r"^\d+(?:\.\d+)*\.\s+[A-Z]", stripped):
        return False
    if re.search(r"\((?:in|In) [^)]+\)", stripped) and re.search(r"\d", stripped):
        return True
    if re.fullmatch(r"(?:19|20)\d{2}(?:\s+(?:19|20)\d{2})+", stripped):
        return True
    if (
        re.match(r"^(Total|Subtotal|Balance at|Opening|Closing)\b", stripped)
        and re.search(r"\d", stripped)
        and not _looks_like_numeric_narrative(stripped)
    ):
        return True
    return _has_numeric_table_layout(stripped)


def _is_contextual_table_line(lines: list[SourceLine], index: int) -> bool:
    """Use nearby confirmed rows for ambiguous flattened table lines."""
    text = lines[index].text.strip()
    if is_table_line(text):
        return True
    if (
        _numeric_cell_count(text) < 2
        or _looks_like_numeric_narrative(text)
        or len(text) > 220
        or re.search(r"[.!?;:]\s*$", text)
    ):
        return False

    words = _ALPHA_WORD_PATTERN.findall(text)
    numbers = list(_NUMERIC_CELL_PATTERN.finditer(text))
    density = len(numbers) / max(1, len(numbers) + len(words))
    if len(words) > 18 or density < 0.15:
        return False

    nearby = lines[max(0, index - 3) : index] + lines[index + 1 : index + 4]
    return any(
        candidate.page_number == lines[index].page_number
        and is_table_line(candidate.text)
        for candidate in nearby
    )


def is_table_footnote(text: str) -> bool:
    return bool(re.match(r"^\(\d+\)\s+\S", text.strip()))


def is_list_line(text: str) -> bool:
    return bool(re.match(r"^(?:[-•▪–]|\([a-zivx]+\))\s+", text.strip(), re.I))


def is_contents_line(text: str) -> bool:
    return bool(re.search(r"\.{5,}\s*\d+\s*$", text.strip()))


def _is_financial_statements_title(text: str) -> bool:
    return bool(
        re.fullmatch(
            r"(?:IFRS\s+)?(?:Consolidated\s+|Company\s+)?Financial Statements",
            text.strip(),
            re.I,
        )
    )


def detect_heading(text: str, current_path: list[tuple[int, str]]) -> tuple[int, str] | None:
    """Return an inferred heading level and normalized heading text."""
    stripped = text.strip()
    if not stripped or len(stripped) > 150 or is_contents_line(stripped):
        return None
    if is_list_line(stripped):
        return None

    bare_number = re.fullmatch(r"(\d+)\.", stripped)
    if bare_number:
        if int(bare_number.group(1)) <= 100:
            return 1, stripped
        return None

    numbered = re.match(
        r"^(\d+(?:\.\d+)*)(\.)?\s+([A-Z][^.!?]{1,130})$", stripped
    )
    if numbered:
        number, final_period, title = numbered.groups()
        parts = number.split(".")
        if len(parts) == 1 and final_period is None:
            return None
        if len(parts) == 1 and int(number) > 100:
            return None
        if len(parts) > 1:
            root_match = re.match(r"^(\d+)\.", current_path[0][1]) if current_path else None
            root_number = int(root_match.group(1)) if root_match else None
            if root_number == int(parts[0]):
                level = len(parts)
            elif root_number is None and int(parts[0]) <= 9:
                level = 2
            else:
                level = 3 + len(parts) - 1
        elif (
            any(level >= 2 for level, _ in current_path)
            or (current_path and "notes to" in current_path[0][1].lower())
        ):
            level = 3
        else:
            level = 1
        return level, f"{number}. {title.strip()}"

    if is_table_line(stripped):
        return None

    if stripped.lower() == "contents":
        return 1, stripped

    document_title = (
        (
            re.match(r"^Notes? to\b", stripped, re.I)
            and not re.search(r"[.!?;:]$", stripped)
        )
        or _is_financial_statements_title(stripped)
        or re.fullmatch(r"Other Supplementary Information", stripped, re.I)
    )
    if document_title:
        return 1, stripped

    return None


def _looks_like_table_caption(lines: list[SourceLine], index: int) -> bool:
    text = lines[index].text
    if len(text) > 180 or is_list_line(text):
        return False
    lookahead = lines[index + 1 : index + 4]
    if text.endswith(":") or text.lower().startswith("the following table"):
        return any(
            _is_contextual_table_line(lines, candidate_index)
            for candidate_index in range(index + 1, min(len(lines), index + 4))
        )
    return (
        len(text) <= 100
        and bool(lookahead)
        and _is_contextual_table_line(lines, index + 1)
    )


def _update_section_path(
    current_path: list[tuple[int, str]], level: int, title: str
) -> list[tuple[int, str]]:
    updated = [(existing_level, text) for existing_level, text in current_path if existing_level < level]
    updated.append((level, title))
    return updated


def _is_title_fragment(text: str) -> bool:
    stripped = text.strip()
    if not stripped or len(stripped) > 100 or re.search(r"[.!?;:]$", stripped):
        return False
    if is_table_line(stripped) or is_list_line(stripped) or is_contents_line(stripped):
        return False
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", stripped)
    if not 1 <= len(words) <= 12:
        return False
    title_words = sum(word[0].isupper() for word in words)
    return title_words / len(words) >= 0.60


def _heading_accepts_continuation(title: str) -> bool:
    lowered = title.lower()
    final_word = lowered.rstrip().split()[-1]
    return (
        re.fullmatch(r"\d+\.", title.strip()) is not None
        or re.match(r"^(?:\d+\.\s+)?notes to\b", lowered) is not None
        or final_word
        in {
            "and",
            "of",
            "to",
            "the",
            "financial",
            "consolidated",
            "other",
        }
    )


def build_structural_blocks(records: list[dict]) -> list[Block]:
    """Convert page text into reusable structural blocks."""
    lines = build_source_lines(records)
    blocks: list[Block] = []
    current_path: list[tuple[int, str]] = []
    index = 0

    while index < len(lines):
        line = lines[index]
        heading = detect_heading(line.text, current_path)
        if heading:
            level, title = heading
            heading_lines = [line]
            while (
                index + 1 < len(lines)
                and lines[index + 1].page_number == line.page_number
                and (
                    _heading_accepts_continuation(title)
                    or _is_financial_statements_title(lines[index + 1].text)
                )
                and _is_title_fragment(lines[index + 1].text)
                and (
                    re.fullmatch(r"\d+\.", title.strip()) is not None
                    or _is_financial_statements_title(lines[index + 1].text)
                    or detect_heading(lines[index + 1].text, current_path) is None
                )
            ):
                index += 1
                heading_lines.append(lines[index])
                title = f"{title} {lines[index].text}".strip()
            current_path = _update_section_path(current_path, level, title)
            blocks.append(
                Block(
                    kind="heading",
                    lines=heading_lines,
                    section_path=tuple(text for _, text in current_path),
                )
            )
            index += 1
            continue

        if is_contents_line(line.text):
            content_lines = [line]
            index += 1
            while index < len(lines) and is_contents_line(lines[index].text):
                content_lines.append(lines[index])
                index += 1
            blocks.append(
                Block(
                    kind="contents",
                    lines=content_lines,
                    section_path=tuple(text for _, text in current_path),
                )
            )
            continue

        if _is_contextual_table_line(lines, index) or _looks_like_table_caption(lines, index):
            table_lines = [line]
            index += 1
            numeric_seen = _is_contextual_table_line(lines, index - 1)
            while index < len(lines):
                candidate = lines[index]
                candidate_heading = detect_heading(candidate.text, current_path)
                if candidate_heading:
                    break
                if _is_contextual_table_line(lines, index):
                    table_lines.append(candidate)
                    numeric_seen = True
                    index += 1
                    continue
                if is_table_footnote(candidate.text) and numeric_seen:
                    table_lines.append(candidate)
                    index += 1
                    continue
                nearby = lines[index + 1 : index + 3]
                if (
                    len(candidate.text) <= 100
                    and any(
                        _is_contextual_table_line(lines, nearby_index)
                        for nearby_index in range(index + 1, min(len(lines), index + 3))
                    )
                ):
                    table_lines.append(candidate)
                    index += 1
                    continue
                break
            blocks.append(
                Block(
                    kind="table",
                    lines=table_lines,
                    section_path=tuple(text for _, text in current_path),
                )
            )
            continue

        if is_list_line(line.text):
            list_lines = [line]
            index += 1
            while index < len(lines):
                candidate = lines[index]
                if is_list_line(candidate.text):
                    list_lines.append(candidate)
                    index += 1
                    continue
                previous = list_lines[-1]
                if (
                    candidate.page_number == previous.page_number
                    and not re.search(r"[.!?]$", previous.text)
                    and not _is_contextual_table_line(lines, index)
                    and detect_heading(candidate.text, current_path) is None
                ):
                    list_lines.append(candidate)
                    index += 1
                    continue
                break
            blocks.append(
                Block(
                    kind="list",
                    lines=list_lines,
                    section_path=tuple(text for _, text in current_path),
                )
            )
            continue

        paragraph_lines = [line]
        index += 1
        while index < len(lines):
            candidate = lines[index]
            previous = paragraph_lines[-1]
            if detect_heading(candidate.text, current_path):
                break
            if is_contents_line(candidate.text) or is_list_line(candidate.text):
                break
            if _is_contextual_table_line(lines, index) or _looks_like_table_caption(lines, index):
                break

            crossed_page = candidate.page_number != previous.page_number
            continues_across_page = crossed_page and (
                candidate.text[:1].islower()
                or not re.search(r"[.!?;:]\s*$", previous.text)
            )
            if crossed_page and not continues_across_page:
                break

            paragraph_lines.append(candidate)
            index += 1
            if re.search(r"[.!?][\"”’)]?\s*$", candidate.text):
                break

        blocks.append(
            Block(
                kind="narrative",
                lines=paragraph_lines,
                section_path=tuple(text for _, text in current_path),
            )
        )

    return [block for block in blocks if block.text]


def _sentence_units(text: str) -> list[str]:
    units = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"“])", text.strip())
    return [unit.strip() for unit in units if unit.strip()]


def _split_units_with_overlap(
    units: list[str],
    counter: TokenCounter,
    maximum: int,
    overlap_tokens: int,
    separator: str,
) -> list[str]:
    expanded_units: list[str] = []
    for unit in units:
        if counter.count(unit) <= maximum:
            expanded_units.append(unit)
        else:
            expanded_units.extend(counter.split_tokens(unit, maximum))

    parts: list[str] = []
    current: list[str] = []
    for unit in expanded_units:
        candidate = separator.join(current + [unit]).strip()
        if current and counter.count(candidate) > maximum:
            parts.append(separator.join(current).strip())
            overlap: list[str] = []
            overlap_count = 0
            for prior_unit in reversed(current):
                unit_count = counter.count(prior_unit)
                if overlap_count + unit_count > overlap_tokens:
                    break
                overlap.insert(0, prior_unit)
                overlap_count += unit_count
            current = overlap + [unit]
            while current and counter.count(separator.join(current)) > maximum:
                current.pop(0)
        else:
            current.append(unit)

    if current:
        parts.append(separator.join(current).strip())
    return parts


def split_oversized_block(
    block: Block,
    counter: TokenCounter,
    maximum: int,
    overlap_tokens: int,
) -> list[Block]:
    """Split one oversized block on sentences or table/list rows."""
    if counter.count(block.text) <= maximum:
        return [block]

    if block.kind in {"table", "list", "contents"}:
        units = [line.text for line in block.lines]
        separator = "\n"
        overlap = 0
    else:
        units = _sentence_units(block.text)
        separator = " "
        overlap = overlap_tokens

    parts = _split_units_with_overlap(
        units=units,
        counter=counter,
        maximum=maximum,
        overlap_tokens=overlap,
        separator=separator,
    )
    return [
        Block(
            kind=block.kind,
            lines=block.lines,
            section_path=block.section_path,
            text_override=part,
        )
        for part in parts
        if part
    ]


def _render_blocks(blocks: list[Block]) -> str:
    return "\n\n".join(block.text for block in blocks if block.text).strip()


def _content_type(blocks: list[Block]) -> str:
    kinds = {block.kind for block in blocks if block.kind != "heading"}
    if not kinds:
        return "narrative"
    if len(kinds) == 1:
        return next(iter(kinds))
    if "table" in kinds:
        return "mixed"
    if kinds == {"narrative", "list"}:
        return "narrative"
    return "mixed"


def _source_spans(blocks: list[Block]) -> list[dict]:
    unique_lines = sorted(
        {
            (line.page_number, line.line_number)
            for block in blocks
            for line in block.lines
        }
    )
    spans: list[dict] = []
    for page_number, line_number in unique_lines:
        if (
            spans
            and spans[-1]["page_number"] == page_number
            and spans[-1]["line_end"] + 1 == line_number
        ):
            spans[-1]["line_end"] = line_number
        else:
            spans.append(
                {
                    "page_number": page_number,
                    "line_start": line_number,
                    "line_end": line_number,
                }
            )
    return spans


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "document"


def _make_chunk(
    blocks: list[Block],
    metadata: dict,
    chunk_index: int,
    counter: TokenCounter,
) -> dict:
    text = _render_blocks(blocks)
    page_numbers = sorted(
        {line.page_number for block in blocks for line in block.lines}
    )
    section_path = next(
        (list(block.section_path) for block in reversed(blocks) if block.section_path),
        [],
    )
    document_slug = _slugify(
        f"{metadata['company']}-{metadata['reporting_year']}-"
        f"{Path(metadata['source_filename']).stem}"
    )
    return {
        "chunk_id": f"{document_slug}-{chunk_index:04d}",
        "company": metadata["company"],
        "reporting_year": metadata["reporting_year"],
        "document_type": metadata["document_type"],
        "source_filename": metadata["source_filename"],
        "chunk_index": chunk_index,
        "page_start": min(page_numbers),
        "page_end": max(page_numbers),
        "page_numbers": page_numbers,
        "section_path": section_path,
        "content_type": _content_type(blocks),
        "token_count": counter.count(text),
        "source_spans": _source_spans(blocks),
        "text": text,
    }


def chunk_page_records(
    records: list[dict], config: ChunkingConfig | None = None
) -> list[dict]:
    """Build deterministic structure-aware chunks from ordered page records."""
    config = config or ChunkingConfig()
    counter = TokenCounter(config.encoding_name)
    blocks = build_structural_blocks(records)
    metadata = {field: records[0][field] for field in REQUIRED_PAGE_FIELDS if field != "text" and field != "page_number"}

    # Leave room for one or more headings that must accompany the next block.
    block_limit = max(32, config.hard_tokens - min(120, config.hard_tokens // 4))
    expanded_blocks: list[Block] = []
    for block in blocks:
        if block.kind == "heading":
            expanded_blocks.append(block)
        else:
            expanded_blocks.extend(
                split_oversized_block(
                    block,
                    counter=counter,
                    maximum=block_limit,
                    overlap_tokens=config.overlap_tokens,
                )
            )

    chunk_blocks: list[list[Block]] = []
    current: list[Block] = []
    pending_headings: list[Block] = []

    def flush_current() -> None:
        nonlocal current
        if current and _render_blocks(current):
            chunk_blocks.append(current)
        current = []

    for block in expanded_blocks:
        if block.kind == "heading":
            flush_current()
            pending_headings.append(block)
            continue

        prefix = pending_headings
        pending_headings = []
        # Very small limits (and the conservative portable tokenizer) can make a
        # complete heading chain larger than the hard limit. Keep the deepest
        # headings that fit; the full hierarchy remains in block.section_path.
        prefix_budget = max(0, config.hard_tokens - counter.count(block.text) - 2)
        if (
            prefix
            and counter.count(_render_blocks(prefix + [block])) > config.hard_tokens
        ):
            fitted: list[Block] = []
            for heading in reversed(prefix):
                candidate = [heading, *fitted]
                if counter.count(_render_blocks(candidate)) <= prefix_budget:
                    fitted = candidate
            prefix = fitted
        incoming = prefix + [block]

        if counter.count(_render_blocks(incoming)) > config.hard_tokens:
            available = max(
                16,
                config.hard_tokens - counter.count(_render_blocks(prefix)) - 2,
            )
            pieces = split_oversized_block(
                block,
                counter=counter,
                maximum=available,
                overlap_tokens=config.overlap_tokens,
            )
            first_piece, *remaining_pieces = pieces
            current = prefix + [first_piece]
            flush_current()
            for piece in remaining_pieces:
                current = [piece]
                flush_current()
            continue

        if not current:
            current = incoming
            continue

        candidate = current + incoming
        candidate_tokens = counter.count(_render_blocks(candidate))
        same_section = current[-1].section_path == block.section_path
        if candidate_tokens <= config.target_tokens:
            current = candidate
        elif candidate_tokens <= config.soft_tokens and same_section:
            current = candidate
        else:
            flush_current()
            current = incoming

    if pending_headings:
        candidate = current + pending_headings
        if candidate and counter.count(_render_blocks(candidate)) <= config.hard_tokens:
            current = candidate
        else:
            flush_current()
            current = pending_headings
    flush_current()

    chunks = [
        _make_chunk(
            blocks=blocks_for_chunk,
            metadata=metadata,
            chunk_index=index,
            counter=counter,
        )
        for index, blocks_for_chunk in enumerate(chunk_blocks, start=1)
    ]

    oversized = [chunk for chunk in chunks if chunk["token_count"] > config.hard_tokens]
    if oversized:
        raise RuntimeError(
            f"Chunking produced {len(oversized)} chunks above the hard token limit"
        )
    if any(not chunk["text"].strip() for chunk in chunks):
        raise RuntimeError("Chunking produced an empty chunk")
    return chunks


def write_chunks_jsonl(chunks: Iterable[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as output_file:
        for chunk in chunks:
            json.dump(chunk, output_file, ensure_ascii=False)
            output_file.write("\n")


def chunk_jsonl(
    input_path: Path,
    output_path: Path,
    config: ChunkingConfig | None = None,
) -> list[dict]:
    records = load_page_records(input_path)
    chunks = chunk_page_records(records, config=config)
    write_chunks_jsonl(chunks, output_path)
    return chunks


def summarize_chunks(chunks: list[dict]) -> dict:
    token_counts = [chunk["token_count"] for chunk in chunks]
    by_type: dict[str, int] = {}
    for chunk in chunks:
        by_type[chunk["content_type"]] = by_type.get(chunk["content_type"], 0) + 1
    return {
        "chunk_count": len(chunks),
        "token_min": min(token_counts),
        "token_median": median(token_counts),
        "token_average": sum(token_counts) / len(token_counts),
        "token_max": max(token_counts),
        "multi_page_chunks": sum(len(chunk["page_numbers"]) > 1 for chunk in chunks),
        "chunks_by_content_type": dict(sorted(by_type.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create structure-aware token-bounded chunks from page JSONL."
    )
    parser.add_argument("input_path", type=Path)
    parser.add_argument("output_path", type=Path)
    parser.add_argument("--target-tokens", type=int, default=600)
    parser.add_argument("--soft-tokens", type=int, default=700)
    parser.add_argument("--hard-tokens", type=int, default=900)
    parser.add_argument("--overlap-tokens", type=int, default=80)
    parser.add_argument("--encoding", default="cl100k_base")
    args = parser.parse_args()

    config = ChunkingConfig(
        target_tokens=args.target_tokens,
        soft_tokens=args.soft_tokens,
        hard_tokens=args.hard_tokens,
        overlap_tokens=args.overlap_tokens,
        encoding_name=args.encoding,
    )
    chunks = chunk_jsonl(args.input_path, args.output_path, config=config)
    summary = summarize_chunks(chunks)
    print(json.dumps(summary, indent=2))
    print(f"Output: {args.output_path}")


if __name__ == "__main__":
    main()
