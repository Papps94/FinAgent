"""Tool traces contain operational facts, never tool payloads or questions."""

from app.tool_trace import safe_argument_summary, safe_result_error_code, safe_result_metadata


def test_argument_summaries_are_strict_allowlists() -> None:
    arguments = '{"query":"private client question and secret", "company":"Airbus", "reporting_year":2025, "top_k":5, "api_key":"secret"}'
    summary = safe_argument_summary("search_reports", arguments)
    assert summary == {"company_filter": True, "year_filter": True, "top_k": 5}
    assert "secret" not in repr(summary)
    assert "Airbus" not in repr(summary)
    assert safe_argument_summary("calculate_roe", '{"net_income":12345,"equity":67890}') == {"input_count": 2}
    assert safe_argument_summary("unknown_tool", arguments) == {}
    assert safe_argument_summary("search_reports", "not-json") == {}


def test_result_summaries_expose_counts_and_allowlisted_status_only() -> None:
    output = '{"sources":[{"text":"private source passage", "secret":"key"}]}'
    metadata = safe_result_metadata("search_reports", output, 1)
    assert metadata == {"source_count": 1, "result_count": 1}
    assert "private" not in repr(metadata)
    assert safe_result_metadata("calculate_financial_ratio", '{"status":"available","value":"123.45"}', 2) == {
        "source_count": 2, "result_status": "available"
    }
    assert safe_result_metadata("search_reports", "not-json", 0) == {"source_count": 0}
    assert safe_result_error_code('{"ok":false,"error":"equity_must_not_be_zero"}') == "equity_must_not_be_zero"
    assert safe_result_error_code('{"ok":false,"error":"secret provider payload"}') == "tool_returned_error"
