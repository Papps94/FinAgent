"""Conservative, offline checks for source-bound numbers in chat answers.

This is a guardrail, not a semantic proof engine. It checks each cited financial
number against the cited source or a successful deterministic financial-tool
result. It never manufactures citations or trusts prior conversation history.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any

from app.models import AnswerSource


_CITATION = re.compile(r"\[S\d+\]")
_NUMBER = re.compile(r"(?<![\w])[-−]?\(?\d{1,3}(?:[,\u00a0\u202f]\d{3})+(?:\.\d+)?\)?%?|(?<![\w])[-−]?\(?\d+(?:\.\d+)?\)?%?")
_WORD = re.compile(r"[a-z]+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z*])")
_STOP = {"the", "a", "an", "and", "or", "of", "in", "for", "to", "was", "were",
         "is", "are", "at", "by", "from", "with", "as", "on", "its", "it", "this",
         "that", "airbus", "safran", "vinci", "eur", "usd", "million", "billion",
         "fy", "year", "reported", "approximately", "about", "increased", "decreased"}
_CONCEPTS = (
    ("total revenue",), ("net income", "attributable", "owners"),
    ("net income",), ("operating profit", "operating income"),
    ("operating margin",), ("net margin",), ("total assets",),
    ("total equity",), ("equity",), ("revenue",), ("roe",), ("roa",),
    ("cash flow",), ("current ratio",), ("debt ratio",),
)
_UP = re.compile(r"\b(increas\w*|grew|rose|higher|improv\w*)\b", re.I)
_DOWN = re.compile(r"\b(decreas\w*|fell|declin\w*|lower|deteriorat\w*)\b", re.I)


def _value(token: str) -> Decimal | None:
    cleaned = (token.strip("%−-() \u00a0\u202f").replace(",", "")
               .replace(" ", "").replace("\u00a0", "").replace("\u202f", ""))
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return None
    return -value if token.startswith(("-", "−", "(")) else value


def _is_year(token: str) -> bool:
    value = _value(token)
    return value is not None and value == int(value) and 1900 <= value <= 2100


def _concept(text: str) -> str | None:
    lowered = text.casefold().replace("_", " ")
    for alternatives in _CONCEPTS:
        for phrase in alternatives:
            if re.search(r"\b" + re.escape(phrase) + r"\b", lowered):
                return phrase
    return None


def _label_matches(claim: str, evidence: str) -> bool:
    claim_concept = _concept(claim)
    if claim_concept:
        evidence_concept = _concept(evidence)
        if evidence_concept:
            if claim_concept == "revenue" and evidence_concept == "total revenue":
                return False
            if claim_concept == "net income" and evidence_concept == "net income":
                return True
            return claim_concept == evidence_concept
        return False
    words = set(_WORD.findall(claim.casefold())) - _STOP
    return not words or bool(words & (set(_WORD.findall(evidence.casefold())) - _STOP))


def _source_supports(claim: str, token: str, source: AnswerSource) -> bool:
    text = source.evidence_text or ""
    if not text:
        return False
    value = _value(token)
    if value is None:
        return False
    if _is_year(token):
        evidence_years = {_value(match.group()) for match in _NUMBER.finditer(text)
                          if _is_year(match.group())}
        return (value in evidence_years if evidence_years
                else int(value) == source.reporting_year)
    claim_years = [int(number) for match in _NUMBER.finditer(claim)
                   if (number := _value(match.group())) is not None
                   and _is_year(match.group())]
    lines = text.splitlines()
    for line_index, line in enumerate(lines):
        for fragment in re.split(r";|(?<=[.!?])\s+(?=[A-Z])", line):
            if not _label_matches(claim, fragment):
                continue
            row_values = [match for match in _NUMBER.finditer(fragment)
                          if not _is_year(match.group())]
            if len(row_values) > 1:
                # A flattened comparative row is safe only when a preceding
                # header establishes the exact year-to-column order.
                if not claim_years:
                    continue
                header_years = next((years for earlier in reversed(lines[:line_index])
                                     if len(years := [int(_value(item.group()))
                                                    for item in _NUMBER.finditer(earlier)
                                                    if _is_year(item.group())]) == len(row_values)), [])
                if not header_years or claim_years[-1] not in header_years:
                    continue
                chosen = row_values[header_years.index(claim_years[-1])]
                if (_value(chosen.group()) == value
                        and ("%" in token) == ("%" in chosen.group())):
                    return True
            elif row_values and _value(row_values[0].group()) == value:
                if ("%" in token) == ("%" in row_values[0].group()):
                    return True
    return False


def _source_has_competing_value(claim: str, token: str, source: AnswerSource) -> bool:
    """A cited same-context row with another value is not corroboration."""
    if _is_year(token):
        return False
    text = source.evidence_text or ""
    return any(
        _label_matches(claim, line)
        and any(not _is_year(match.group()) for match in _NUMBER.finditer(line))
        and not _source_supports(claim, token, source)
        for line in text.splitlines()
    )


def _tool_supports(claim: str, token: str, source_id: str,
                   tool_outputs: list[dict[str, Any]]) -> bool:
    """Only available, source-linked values from successful tools are authoritative."""
    value = _value(token)
    if value is None:
        return False

    def walk(node: Any, inherited_label: str = "") -> bool:
        if isinstance(node, list):
            return any(walk(item, inherited_label) for item in node)
        if not isinstance(node, dict):
            return False
        status = node.get("status")
        if status in {"missing", "ambiguous", "unverified", "unavailable",
                      "not_comparable", "review_required", "rejected"}:
            return False
        label = str(node.get("concept") or node.get("metric_name") or
                    node.get("label") or inherited_label)
        refs = node.get("source_ids", [])
        if isinstance(refs, list) and source_id in refs and _label_matches(claim, label):
            for key in ("value", "normalized_value", "absolute_change",
                        "percentage_change", "display_percentage_change", "change"):
                raw = node.get(key)
                percent_value = (key in {"percentage_change", "display_percentage_change"}
                                 or str(node.get("unit", "")).casefold() in
                                 {"%", "percent", "percentage"})
                if (raw is not None and _value(str(raw)) == value
                        and ("%" in token) == percent_value):
                    return True
        return any(walk(child, label) for key, child in node.items()
                   if key not in {"sources", "text", "evidence_text", "provenance"})

    return any(walk(output) for output in tool_outputs)


def _nearest_company(claim: str, position: int,
                     sources: list[AnswerSource]) -> str | None:
    mentions: list[tuple[int, str]] = []
    for source in sources:
        name = source.company.casefold().strip()
        if not name:
            continue
        short = name.split()[0]
        for match in re.finditer(r"\b" + re.escape(short) + r"\b", claim.casefold()):
            mentions.append((match.start(), source.company))
    before = [item for item in mentions if item[0] <= position]
    if before:
        return max(before)[1]
    first = re.match(r"\s*(?:[|*#>]+\s*)?([A-Z][A-Za-z&-]+)\b", claim)
    if first and first.group(1).casefold() not in {
        "a", "an", "the", "in", "for", "during", "as", "by", "compared",
        "among", "its", "both", "at", "on", "from", "between", "based",
        "according", "revenue", "net", "operating", "total", "fy", "eur",
        "usd", "source", "financial",
    }:
        return first.group(1)
    return None


def _direction_supported(claim: str, refs: list[str],
                         sources: dict[str, AnswerSource],
                         tool_outputs: list[dict[str, Any]]) -> bool:
    direction = 1 if _UP.search(claim) else -1 if _DOWN.search(claim) else 0
    if not direction:
        return True
    for ref in refs:
        evidence = sources[ref].evidence_text or ""
        for line in evidence.splitlines():
            if (_label_matches(claim, line)
                    and (_UP.search(line) if direction > 0 else _DOWN.search(line))):
                return True

    def walk(node: Any) -> bool:
        if isinstance(node, list):
            return any(walk(item) for item in node)
        if not isinstance(node, dict):
            return False
        if (node.get("status") == "available"
                and _label_matches(claim, str(node.get("concept") or ""))
                and set(node.get("source_ids", [])) <= set(refs)
                and node.get("source_ids")):
            delta = _value(str(node.get("absolute_change") or
                               node.get("percentage_change") or ""))
            if delta is not None and delta * direction > 0:
                return True
        return any(walk(value) for key, value in node.items()
                   if key not in {"sources", "text", "evidence_text", "provenance"})

    return any(walk(output) for output in tool_outputs)


def answer_is_supported(answer: str, sources: list[AnswerSource],
                        tool_outputs: list[dict[str, Any]],
                        question: str = "") -> bool:
    """Require each cited financial number to agree with every attached source.

    General answers without current sources remain possible. Deterministic
    tool calculations without provenance are checked against their tool value,
    but are not represented as source-cited report facts.
    """
    known = {source.source_id: source for source in sources}
    cited_any = {match[1:-1] for match in _CITATION.findall(answer)}
    if not cited_any <= known.keys():
        return False
    if known and not cited_any:
        return (bool(re.search(r"\b(insufficient|cannot verify|not enough evidence|"
                               r"unavailable|could not confirm)\b", answer, re.I))
                and not any(not _is_year(match.group())
                            for match in _NUMBER.finditer(answer)))
    if not known:
        hypothetical = (bool(re.search(r"\b(if|suppose|hypothetical|for example)\b|"
                                       r"\bfor\s+\d+.*\b(?:and|,)\s+\d+",
                                       question, re.I))
                        and not re.search(r"\b(?:19|20)\d{2}\b", question))
        for line in answer.splitlines():
            for claim in _SENTENCE.split(line):
                if ((_concept(claim) or _concept(question) or tool_outputs)
                        and any(not _is_year(match.group())
                                for match in _NUMBER.finditer(claim))
                        and not hypothetical):
                    return False
        return True
    for line in answer.splitlines():
        for claim in _SENTENCE.split(line):
            stripped = _CITATION.sub("", claim)
            numbers = list(_NUMBER.finditer(stripped))
            refs = [match[1:-1] for match in _CITATION.findall(claim)]
            if not numbers and not _concept(stripped):
                continue
            if not refs:
                if numbers and all(_is_year(number.group()) for number in numbers):
                    continue
                return False
            if not _direction_supported(stripped, refs, known, tool_outputs):
                return False
            if not numbers:
                if not any(_label_matches(stripped, line)
                           for ref in refs for line in
                           (known[ref].evidence_text or "").splitlines()):
                    return False
                continue
            for number in numbers:
                token = number.group()
                company = _nearest_company(stripped, number.start(), sources)
                supporters = [ref for ref in refs if
                              (company is None or
                               known[ref].company.casefold().startswith(company.casefold())) and (
                              _source_supports(stripped, token, known[ref]) or
                              _tool_supports(stripped, token, ref, tool_outputs))]
                if not supporters:
                    return False
                for ref in refs:
                    source = known[ref]
                    if ref in supporters or not _source_has_competing_value(
                        stripped, token, source
                    ):
                        continue
                    if any(known[supporter].company == source.company and
                           known[supporter].reporting_year == source.reporting_year
                           for supporter in supporters):
                        return False
    return True
