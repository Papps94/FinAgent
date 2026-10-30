"""Deterministic validation for document-driven statement extraction."""

from __future__ import annotations

import calendar
import hashlib
import re
import uuid
from decimal import Decimal
from typing import Iterable, Sequence

from app.fact_extraction import parse_financial_number
from app.financial_facts import FinancialScale, PeriodType
from app.statement_models import (
    EvidenceRole,
    EvidenceSpanRecord,
    ExtractionCoverage,
    MeasureRelationshipRecord,
    ReportedMeasureCandidate,
    ReportedMeasureRecord,
    ReportedValueRecord,
    SourceLine,
    StatementContext,
    StatementExtractionBatch,
    StatementInventory,
    StatementType,
    ReportedAccountingBasis,
    ReportedConsolidationScope,
    UnitKind,
    ValidationStatus,
)


STATEMENT_SCHEMA_VERSION = "financial-statement-knowledge-v2"
STATEMENT_PROMPT_VERSION = "document-driven-income-statement-v1"
BALANCE_SHEET_PROMPT_VERSION = "document-driven-balance-sheet-v2"
CASH_FLOW_PROMPT_VERSION = "document-driven-cash-flow-v2"


def prompt_version_for(statement_type: StatementType) -> str:
    return {
        StatementType.CONSOLIDATED_INCOME_STATEMENT: STATEMENT_PROMPT_VERSION,
        StatementType.CONSOLIDATED_BALANCE_SHEET: BALANCE_SHEET_PROMPT_VERSION,
        StatementType.CONSOLIDATED_CASH_FLOW_STATEMENT: CASH_FLOW_PROMPT_VERSION,
    }[statement_type]

_NUMBER_PATTERN = re.compile(
    r"(?<![\d,.])\(?[+\-\u2212]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\)?(?![\d,.])"
)
_YEAR_PATTERN = re.compile(r"(?<!\d)(?:19|20|21)\d{2}(?!\d)")


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def _stable_id(namespace: str, *parts: object) -> str:
    identity = "|".join(str(part) for part in parts)
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"finagent://{namespace}/{identity}"))


def statement_cache_key(
    context_or_artifact_hash: StatementContext | str,
    *,
    document_id: str,
    extractor_provider: str,
    extractor_model: str,
    schema_version: str = STATEMENT_SCHEMA_VERSION,
    prompt_version: str = STATEMENT_PROMPT_VERSION,
) -> str:
    artifact_hash = (
        context_or_artifact_hash.artifact_sha256
        if isinstance(context_or_artifact_hash, StatementContext)
        else context_or_artifact_hash
    )
    source = "|".join(
        (
            document_id,
            artifact_hash,
            extractor_provider,
            extractor_model,
            schema_version,
            prompt_version,
        )
    )
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _line_lookup(context: StatementContext) -> dict[str, SourceLine]:
    return {line.line_id: line for line in context.source_lines}


def _contiguous_lines(
    context: StatementContext, line_ids: Sequence[str]
) -> tuple[tuple[SourceLine, ...] | None, tuple[str, ...]]:
    if not line_ids:
        return None, ("evidence_line_ids_are_empty",)
    positions = {line.line_id: index for index, line in enumerate(context.source_lines)}
    if any(line_id not in positions for line_id in line_ids):
        return None, ("evidence_line_not_found_in_statement_context",)
    indexes = [positions[line_id] for line_id in line_ids]
    if indexes != sorted(indexes) or indexes != list(range(indexes[0], indexes[-1] + 1)):
        return None, ("evidence_lines_are_not_contiguous_and_ordered",)
    return tuple(context.source_lines[index] for index in indexes), ()


def _span(
    context: StatementContext,
    statement_id: str,
    role: EvidenceRole,
    line_ids: Sequence[str],
) -> tuple[EvidenceSpanRecord | None, tuple[str, ...]]:
    lines, issues = _contiguous_lines(context, line_ids)
    if lines is None:
        return None, issues
    text = "\n".join(line.text for line in lines)
    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    chunk_ids = {line.chunk_id for line in lines}
    return EvidenceSpanRecord(
        evidence_span_id=_stable_id(
            "statement-evidence",
            statement_id,
            role.value,
            ",".join(line_ids),
            text_hash,
        ),
        role=role,
        chunk_id=next(iter(chunk_ids)) if len(chunk_ids) == 1 else None,
        page_start=lines[0].page_number,
        page_end=lines[-1].page_number,
        line_start=lines[0].page_line_number,
        line_end=lines[-1].page_line_number,
        exact_text=text,
        exact_text_sha256=text_hash,
    ), ()


def _ordered_tokens_occur(text: str, tokens: Sequence[str]) -> bool:
    cursor = 0
    for token in tokens:
        pattern = rf"(?<![\d,.]){re.escape(token.strip())}(?![\d,.])"
        match = re.search(pattern, text[cursor:])
        if match is None:
            return False
        cursor += match.end()
    return True


def _header_years(text: str) -> list[int]:
    return [int(value) for value in _YEAR_PATTERN.findall(text)]


def _recover_structural_span(
    context: StatementContext,
    statement_id: str,
    role: EvidenceRole,
    statement_title: str,
) -> EvidenceSpanRecord | None:
    """Recover one exact, unambiguous canonical header, never a value row.

    Some model outputs cite repeated page headers with non-contiguous IDs. The
    fallback binds to an actual source line; it never combines distant text.
    """
    if role not in {
        EvidenceRole.STATEMENT_HEADING, EvidenceRole.YEAR_HEADER,
        EvidenceRole.UNIT_HEADER, EvidenceRole.ACCOUNTING_BASIS,
        EvidenceRole.CONSOLIDATION_SCOPE,
    }:
        return None
    titles = {
        StatementType.CONSOLIDATED_BALANCE_SHEET: ("balance sheet", "statement of financial position"),
        StatementType.CONSOLIDATED_CASH_FLOW_STATEMENT: ("cash flow statement", "statement of cash flows"),
    }
    terms = titles.get(context.statement_type, ())
    candidates: list[SourceLine] = []
    for line in context.source_lines:
        normalized = _normalize(line.text)
        if role == EvidenceRole.STATEMENT_HEADING:
            match = _normalize(statement_title) in normalized and any(term in normalized for term in terms)
        elif role == EvidenceRole.YEAR_HEADER:
            years = _header_years(line.text)
            match = (len(years) == 2 and context.reporting_year in years
                     and any(marker in normalized for marker in ("million", "thousand", "note", "31/12", "dec.")))
        elif role == EvidenceRole.UNIT_HEADER:
            match = (len(_header_years(line.text)) == 2 and
                     any(marker in normalized for marker in ("million", "thousand")))
        elif role == EvidenceRole.ACCOUNTING_BASIS:
            match = "ifrs" in normalized and "consolidated" in normalized and any(term in normalized for term in terms)
        else:
            match = "consolidated" in normalized and any(term in normalized for term in terms)
        if match:
            candidates.append(line)
    if not candidates or len({_normalize(item.text) for item in candidates}) != 1:
        return None
    first = candidates[0]
    line_ids = [first.line_id]
    if role == EvidenceRole.STATEMENT_HEADING:
        index = context.source_lines.index(first)
        if index + 1 < len(context.source_lines):
            following = context.source_lines[index + 1]
            if following.page_number == first.page_number and re.search(
                r"\b31\s+december\b", following.text.casefold()
            ):
                line_ids.append(following.line_id)
    span, _ = _span(context, statement_id, role, line_ids)
    return span


def _instant_date_supported(text: str, day: int, month: int) -> bool:
    normalized = _normalize(text)
    name = calendar.month_name[month].casefold()
    abbreviated = calendar.month_abbr[month].casefold()
    return bool(
        re.search(rf"\b{day}\s+{name}\b|\b{abbreviated}\.?\s*{day}\b", normalized)
        or re.search(rf"\b{day:02d}[/-]{month:02d}[/-](?:19|20|21)\d{{2}}\b", normalized)
    )


def _unit_supported(
    text: str, currency: str | None, scale: FinancialScale | None
) -> bool:
    normalized = text.casefold()
    if currency:
        markers = {
            "EUR": ("eur", "euro", "€", "â‚¬", "ã¢â€šâ¬"),
            "USD": ("usd", "dollar", "$"),
            "GBP": ("gbp", "pound", "£", "â£"),
        }.get(currency, (currency.casefold(),))
        if not any(marker in normalized for marker in markers):
            return False
    if scale:
        scale_markers = {
            FinancialScale.UNIT: (),
            FinancialScale.THOUSAND: ("thousand", "000s", "'000"),
            FinancialScale.MILLION: ("million", "millions"),
            FinancialScale.BILLION: ("billion", "billions"),
        }[scale]
        if scale_markers and not any(marker in normalized for marker in scale_markers):
            return False
    return True


def _normalized_currency(value: str | None) -> tuple[str | None, str | None]:
    if value is None:
        return None, None
    normalized = value.strip()
    aliases = {
        "€": "EUR",
        "â‚¬": "EUR",
        "eur": "EUR",
        "euro": "EUR",
        "euros": "EUR",
        "$": "USD",
        "usd": "USD",
        "£": "GBP",
        "â£": "GBP",
        "gbp": "GBP",
    }
    folded = normalized.casefold()
    if folded in aliases:
        return aliases[folded], None
    upper = normalized.upper()
    if len(upper) == 3 and upper.isalpha():
        return upper, None
    return None, "unsupported_currency_label"


def _numeric_row_candidates(
    lines: Iterable[SourceLine], excluded_line_ids: frozenset[str] = frozenset()
) -> list[SourceLine]:
    result: list[SourceLine] = []
    for line in lines:
        if line.line_id in excluded_line_ids:
            continue
        text = line.text.strip()
        matches = list(_NUMBER_PATTERN.finditer(text))
        tokens = [match.group(0) for match in matches]
        if len(tokens) < 2:
            continue
        if text[matches[-1].end() :].strip(" .;:,*†‡"):
            continue
        prefix = text[: matches[0].start()].strip()
        years = _header_years(text)
        normalized = _normalize(text)
        # Repeated document furniture often contains a reporting year and page
        # number, which is numeric but is not a financial statement row.
        if any(
            marker in normalized
            for marker in (
                "financial statements",
                "annual report",
                "universal registration document",
            )
        ):
            continue
        if any(
            marker in normalized
            for marker in ("year ended", "years ended", "at december", "as of december")
        ):
            continue
        if years and len(years) == len(tokens) and (
            "million" in normalized or "thousand" in normalized or "note" in normalized
        ):
            continue
        if not any(character.isalpha() for character in prefix):
            continue
        if len(text.split()) > 30 and any(mark in text for mark in (". ", "; ")):
            continue
        result.append(line)
    return result


def _measure_status(
    objective_issues: Sequence[str], ambiguity_reason: str | None
) -> ValidationStatus:
    if any(issue.startswith("evidence_") for issue in objective_issues):
        return ValidationStatus.REJECTED
    if objective_issues or ambiguity_reason:
        return ValidationStatus.REVIEW_REQUIRED
    return ValidationStatus.VALIDATED


def _validate_measure(
    candidate: ReportedMeasureCandidate,
    *,
    context: StatementContext,
    statement_id: str,
    header_years: Sequence[int],
    header_text: str,
    heading_text: str,
    statement_type: StatementType,
    unit_text: str,
    default_currency: str | None,
    default_scale: FinancialScale | None,
) -> tuple[ReportedMeasureRecord, tuple[EvidenceSpanRecord, ...]]:
    currency, currency_issue = _normalized_currency(candidate.currency or default_currency)
    evidence, evidence_issues = _span(
        context,
        statement_id,
        EvidenceRole.VALUE_ROW,
        candidate.value_row_line_ids,
    )
    issues = list(evidence_issues)
    if currency_issue:
        issues.append(currency_issue)
    if evidence is None:
        return (
            ReportedMeasureRecord(
                reported_measure_id=_stable_id(
                    "reported-measure",
                    statement_id,
                    candidate.row_order,
                    candidate.original_label,
                    candidate.local_id,
                ),
                extractor_local_id=candidate.local_id,
                original_label=candidate.original_label,
                row_order=candidate.row_order,
                presentation=candidate.presentation,
                attribution=candidate.attribution,
                unit_kind=candidate.unit_kind,
                unit_label=candidate.unit_label,
                currency=currency,
                scale=candidate.scale,
                characteristics=candidate.characteristics,
                validation_status=ValidationStatus.REJECTED,
                validation_issues=tuple(issues),
                ambiguity_reason=candidate.ambiguity_reason,
            ),
            (),
        )

    row_text = evidence.exact_text
    if _normalize(candidate.original_label) not in _normalize(row_text):
        issues.append("original_label_not_found_in_value_row")
    ordered_values = sorted(candidate.values, key=lambda item: item.column_index)
    if not _ordered_tokens_occur(row_text, [item.raw_value_text for item in ordered_values]):
        issues.append("reported_values_do_not_match_source_order")

    scale = candidate.scale or default_scale
    if candidate.unit_kind == UnitKind.MONETARY and (currency is None or scale is None):
        issues.append("monetary_measure_requires_currency_and_scale")
    if candidate.unit_kind in {UnitKind.MONETARY, UnitKind.PER_SHARE} and not _unit_supported(
        unit_text, currency, scale
    ):
        issues.append("currency_or_scale_not_supported_by_unit_header")

    measure_id = _stable_id(
        "reported-measure",
        statement_id,
        candidate.row_order,
        candidate.original_label,
        evidence.evidence_span_id,
    )
    note_offset = int(
        "note" in _normalize(header_text)
        and bool(ordered_values)
        and all(
            0 <= item.column_index - 1 < len(header_years)
            and header_years[item.column_index - 1] == item.fiscal_year
            for item in ordered_values
        )
    )
    values: list[ReportedValueRecord] = []
    for item in ordered_values:
        value_issues: list[str] = []
        parsed: Decimal | None = None
        try:
            parsed = parse_financial_number(item.raw_value_text)
        except ValueError:
            value_issues.append("invalid_numeric_value")
        year_column_index = item.column_index - note_offset
        if year_column_index < 0 or year_column_index >= len(header_years):
            value_issues.append("column_index_outside_year_header")
        elif header_years[year_column_index] != item.fiscal_year:
            value_issues.append("fiscal_year_does_not_match_column_order")
        if (
            str(item.fiscal_year) not in item.original_column_header
            or _normalize(item.original_column_header) not in _normalize(header_text)
        ):
            value_issues.append("column_header_does_not_match_fiscal_year")
        if item.period_end.year != item.fiscal_year:
            value_issues.append("period_end_does_not_match_fiscal_year")
        if statement_type == StatementType.CONSOLIDATED_BALANCE_SHEET:
            if item.period_type != PeriodType.INSTANT:
                value_issues.append("balance_sheet_value_must_be_instant")
            elif not _instant_date_supported(
                heading_text + "\n" + header_text,
                item.period_end.day,
                item.period_end.month,
            ):
                value_issues.append("balance_sheet_date_not_supported_by_header")
        elif item.period_type != PeriodType.DURATION:
            value_issues.append("flow_statement_value_must_be_duration")
        value_status = (
            ValidationStatus.VALIDATED
            if not value_issues
            else ValidationStatus.REVIEW_REQUIRED
        )
        values.append(
            ReportedValueRecord(
                reported_value_id=_stable_id(
                    "reported-value",
                    measure_id,
                    item.fiscal_year,
                    item.column_index,
                    item.raw_value_text,
                ),
                fiscal_year=item.fiscal_year,
                column_index=item.column_index,
                original_column_header=item.original_column_header,
                raw_value_text=item.raw_value_text,
                parsed_decimal=str(parsed) if parsed is not None else None,
                period_start=item.period_start,
                period_end=item.period_end,
                period_type=item.period_type,
                currency=currency,
                scale=scale,
                validation_status=value_status,
                validation_issues=tuple(value_issues),
                evidence_span_id=evidence.evidence_span_id,
            )
        )
        issues.extend(value_issues)

    unique_issues = tuple(dict.fromkeys(issues))
    status = _measure_status(unique_issues, candidate.ambiguity_reason)
    return (
        ReportedMeasureRecord(
            reported_measure_id=measure_id,
            extractor_local_id=candidate.local_id,
            original_label=candidate.original_label,
            row_order=candidate.row_order,
            presentation=candidate.presentation,
            attribution=candidate.attribution,
            unit_kind=candidate.unit_kind,
            unit_label=candidate.unit_label,
            currency=currency,
            scale=scale,
            characteristics=candidate.characteristics,
            validation_status=status,
            validation_issues=unique_issues,
            ambiguity_reason=candidate.ambiguity_reason,
            evidence_span_ids=(evidence.evidence_span_id,),
            values=tuple(values),
        ),
        (evidence,),
    )


def validate_statement_extraction(
    batch: StatementExtractionBatch,
    context: StatementContext,
    *,
    extractor_provider: str,
    extractor_model: str,
    usage: dict[str, int] | None = None,
    schema_version: str = STATEMENT_SCHEMA_VERSION,
    prompt_version: str = STATEMENT_PROMPT_VERSION,
) -> StatementInventory:
    """Validate a GPT statement inventory against exact canonical source lines."""

    cache_key = statement_cache_key(
        context,
        document_id=context.document_id,
        extractor_provider=extractor_provider,
        extractor_model=extractor_model,
        schema_version=schema_version,
        prompt_version=prompt_version,
    )
    run_id = _stable_id("statement-run", cache_key)
    logical_statement_id = _stable_id(
        "logical-statement",
        context.document_id,
        context.statement_type.value,
        context.page_start,
        context.page_end,
    )
    statement_id = _stable_id(
        "statement-version",
        logical_statement_id,
        context.source_sha256,
        schema_version,
        prompt_version,
        extractor_provider,
        extractor_model,
    )
    issues: list[str] = []
    spans: dict[str, EvidenceSpanRecord] = {}

    for role, line_ids in (
        (EvidenceRole.STATEMENT_HEADING, batch.heading_line_ids),
        (EvidenceRole.YEAR_HEADER, batch.year_header_line_ids),
        (EvidenceRole.UNIT_HEADER, batch.unit_header_line_ids),
        (EvidenceRole.ACCOUNTING_BASIS, batch.accounting_basis_line_ids),
        (EvidenceRole.CONSOLIDATION_SCOPE, batch.consolidation_scope_line_ids),
    ):
        span, span_issues = _span(context, statement_id, role, line_ids)
        if (span is not None and role == EvidenceRole.STATEMENT_HEADING
                and context.statement_type == StatementType.CONSOLIDATED_BALANCE_SHEET):
            extended = _recover_structural_span(context, statement_id, role, batch.statement_title)
            if extended is not None and extended.exact_text.startswith(span.exact_text):
                span = extended
        if span is None and context.statement_type != StatementType.CONSOLIDATED_INCOME_STATEMENT:
            span = _recover_structural_span(
                context, statement_id, role, batch.statement_title
            )
        if span is None:
            issues.extend(span_issues)
        if span is not None:
            spans[span.evidence_span_id] = span

    heading_text = "\n".join(
        spans[span_id].exact_text
        for span_id in spans
        if spans[span_id].role == EvidenceRole.STATEMENT_HEADING
    )
    year_text = "\n".join(
        spans[span_id].exact_text
        for span_id in spans
        if spans[span_id].role == EvidenceRole.YEAR_HEADER
    )
    unit_text = "\n".join(
        spans[span_id].exact_text
        for span_id in spans
        if spans[span_id].role == EvidenceRole.UNIT_HEADER
    )
    basis_text = "\n".join(
        spans[span_id].exact_text
        for span_id in spans
        if spans[span_id].role == EvidenceRole.ACCOUNTING_BASIS
    )
    scope_text = "\n".join(
        spans[span_id].exact_text
        for span_id in spans
        if spans[span_id].role == EvidenceRole.CONSOLIDATION_SCOPE
    )
    if _normalize(batch.statement_title) not in _normalize(heading_text):
        issues.append("statement_title_not_found_in_heading_evidence")
    if batch.statement_type != context.statement_type:
        issues.append("statement_type_does_not_match_located_context")
    header_years = _header_years(year_text)
    if not header_years:
        issues.append("year_header_contains_no_fiscal_years")
    default_currency, default_currency_issue = _normalized_currency(batch.default_currency)
    if default_currency_issue:
        issues.append(default_currency_issue)
    if not _unit_supported(unit_text, default_currency, batch.default_scale):
        issues.append("statement_currency_or_scale_not_supported")
    normalized_basis = _normalize(basis_text)
    if batch.accounting_basis == ReportedAccountingBasis.IFRS and "ifrs" not in normalized_basis:
        issues.append("ifrs_basis_not_supported_by_evidence")
    elif (
        batch.accounting_basis == ReportedAccountingBasis.ADJUSTED
        and "adjusted" not in normalized_basis
    ):
        issues.append("adjusted_basis_not_supported_by_evidence")
    normalized_scope = _normalize(scope_text)
    if (
        batch.consolidation_scope == ReportedConsolidationScope.CONSOLIDATED
        and "consolidated" not in normalized_scope
        and "group financial statements" not in normalized_scope
    ):
        issues.append("consolidated_scope_not_supported_by_evidence")

    measures: list[ReportedMeasureRecord] = []
    for candidate in sorted(batch.measures, key=lambda item: (item.row_order, item.local_id)):
        measure, measure_spans = _validate_measure(
            candidate,
            context=context,
            statement_id=statement_id,
            header_years=header_years,
            header_text=year_text,
            heading_text=heading_text,
            statement_type=context.statement_type,
            unit_text=unit_text,
            default_currency=default_currency,
            default_scale=batch.default_scale,
        )
        measures.append(measure)
        for span in measure_spans:
            spans[span.evidence_span_id] = span

    local_to_measure = {
        measure.extractor_local_id: measure.reported_measure_id for measure in measures
    }
    relationships: list[MeasureRelationshipRecord] = []
    for candidate in batch.relationships:
        relationship_issues: list[str] = []
        relationship_span, span_issues = _span(
            context,
            statement_id,
            EvidenceRole.RELATIONSHIP,
            candidate.evidence_line_ids,
        )
        relationship_issues.extend(span_issues)
        source_id = local_to_measure.get(candidate.source_local_id)
        target_id = local_to_measure.get(candidate.target_local_id)
        if source_id is None or target_id is None:
            relationship_issues.append("relationship_references_unstored_measure")
        evidence_ids: tuple[str, ...] = ()
        if relationship_span is not None:
            spans[relationship_span.evidence_span_id] = relationship_span
            evidence_ids = (relationship_span.evidence_span_id,)
        if source_id is None or target_id is None:
            continue
        relationships.append(
            MeasureRelationshipRecord(
                relationship_id=_stable_id(
                    "measure-relationship",
                    statement_id,
                    source_id,
                    target_id,
                    candidate.relationship_type,
                ),
                source_measure_id=source_id,
                target_measure_id=target_id,
                relationship_type=candidate.relationship_type,
                explanation=candidate.explanation,
                validation_status=(
                    ValidationStatus.VALIDATED
                    if not relationship_issues
                    else ValidationStatus.REVIEW_REQUIRED
                ),
                validation_issues=tuple(dict.fromkeys(relationship_issues)),
                evidence_span_ids=evidence_ids,
            )
        )

    excluded_headers = frozenset(
        (*batch.heading_line_ids, *batch.year_header_line_ids, *batch.unit_header_line_ids)
    )
    candidates = _numeric_row_candidates(context.source_lines, excluded_headers)
    extracted_line_ids = {
        line_id
        for candidate in batch.measures
        for line_id in candidate.value_row_line_ids
    }
    omitted = [line for line in candidates if line.line_id not in extracted_line_ids]
    extracted_count = len(candidates) - len(omitted)
    coverage = ExtractionCoverage(
        candidate_numeric_rows=len(candidates),
        extracted_numeric_rows=extracted_count,
        coverage_ratio=(extracted_count / len(candidates) if candidates else 1.0),
        omitted_line_ids=tuple(line.line_id for line in omitted),
        omitted_rows=tuple(line.text for line in omitted),
    )
    if omitted:
        issues.append("potential_numeric_rows_were_omitted")
    if not measures:
        issues.append("no_reported_measures_extracted")
    if any(measure.validation_status != ValidationStatus.VALIDATED for measure in measures):
        issues.append("one_or_more_measures_require_review")
    unique_issues = tuple(dict.fromkeys(issues))
    status = (
        ValidationStatus.VALIDATED
        if not unique_issues
        else ValidationStatus.REVIEW_REQUIRED
    )
    return StatementInventory(
        run_id=run_id,
        cache_key=cache_key,
        logical_statement_id=logical_statement_id,
        statement_id=statement_id,
        document_id=context.document_id,
        document_content_sha256=context.document_content_sha256,
        artifact_sha256=context.artifact_sha256,
        company=context.company,
        reporting_year=context.reporting_year,
        document_type=context.document_type,
        source_filename=context.source_filename,
        statement_type=context.statement_type,
        statement_title=batch.statement_title,
        reporting_entity=batch.reporting_entity,
        accounting_basis=batch.accounting_basis,
        consolidation_scope=batch.consolidation_scope,
        default_currency=default_currency,
        default_scale=batch.default_scale,
        page_start=context.page_start,
        page_end=context.page_end,
        source_sha256=context.source_sha256,
        extractor_provider=extractor_provider,
        extractor_model=extractor_model,
        extraction_schema_version=schema_version,
        extraction_prompt_version=prompt_version,
        validation_status=status,
        validation_issues=unique_issues,
        evidence_spans=tuple(sorted(spans.values(), key=lambda item: item.evidence_span_id)),
        measures=tuple(measures),
        relationships=tuple(relationships),
        coverage=coverage,
        usage=usage or {},
    )
