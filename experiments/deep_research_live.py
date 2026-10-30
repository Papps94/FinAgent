"""Live, opt-in chat/PDF smoke benchmark using the existing HTTP services.

This script makes paid OpenAI calls. It never reads or writes credentials itself.
Run only when explicitly choosing to exercise the live benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.conversation_store import ConversationStore
from app.financial_report_jobs import ReportJobStore, ReportManager
from app.main import app, get_conversation_store, get_report_manager


QUESTION = (
    "Investigate material financial developments for Airbus and Safran across "
    "FY2024–FY2025. Quantify revenue, operating-profit, net-income and cash-flow "
    "movements with validated sources; explain the Safran net-income reversal "
    "and any margin divergence only where financial-statement notes support a "
    "driver. Compare compatible results and identify unresolved evidence gaps."
)


def run(output_dir: Path, model: str, effort: str, mode: str = "both",
        question: str = QUESTION) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    conversations = ConversationStore(output_dir / "conversations.sqlite3")
    manager = ReportManager(ReportJobStore(output_dir / "jobs.sqlite3",
                                           output_dir / "pdf"))
    manager.store.initialize()
    app.dependency_overrides[get_conversation_store] = lambda: conversations
    app.dependency_overrides[get_report_manager] = lambda: manager
    record: dict = {"question": question, "model_requested": model,
                    "reasoning_effort_requested": effort}
    try:
        client = TestClient(app)
        if mode in {"both", "chat"}:
            session = client.post("/conversations", json={"model": model,
                                                           "reasoning_effort": effort})
            record["conversation_http_status"] = session.status_code
            if session.status_code == 201:
                conversation_id = session.json()["id"]
                chat = client.post("/ask", json={"question": question,
                                                 "conversation_id": conversation_id})
                record["chat_http_status"] = chat.status_code
                if chat.status_code == 200:
                    payload = chat.json()
                    record["chat"] = {
                        "answer": payload["answer"],
                        "model_used": payload.get("model_used"),
                        "reasoning_effort_used": payload.get("reasoning_effort_used"),
                        "sources": payload.get("sources", []),
                        "tool_trace": payload.get("tool_trace", []),
                    }
                else:
                    record["chat_error_status"] = chat.status_code
        report_request = {
            "report_type": "company_comparison", "company_ids": ["airbus", "safran"],
            "fiscal_years": [2024, 2025],
            "analytical_brief": question, "model": model, "reasoning_effort": effort,
        }
        if mode in {"both", "report"}:
            queued = client.post("/reports", json=report_request)
            record["report_http_status"] = queued.status_code
            if queued.status_code == 202:
                report_id = queued.json()["report_id"]
                claimed = manager.store.claim_next()
                if claimed is not None and claimed.report_id == report_id:
                    manager.process_one(claimed)
                status = client.get(f"/reports/{report_id}")
                record["report_job"] = status.json()
                if record["report_job"].get("status") == "completed":
                    download = client.get(f"/reports/{report_id}/download")
                    record["download_http_status"] = download.status_code
                    record["download_bytes"] = len(download.content)
                    record["pdf_path"] = str(manager.download_path(report_id).resolve())
                    record["research_audit_path"] = str(
                        manager.download_path(report_id).with_suffix(".research.json").resolve())
    finally:
        app.dependency_overrides.clear()
    (output_dir / "result.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("data/reports/deep_research_benchmark"))
    parser.add_argument("--model", default="gpt-6-sol")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--mode", choices=["chat", "report", "both"], default="both")
    parser.add_argument("--brief", default=QUESTION,
                        help="Analytical request used by chat and report (same company/year scope).")
    args = parser.parse_args()
    result = run(args.output_dir, args.model, args.effort, args.mode, args.brief)
    chat = result.get("chat", {})
    print(json.dumps({
        "chat_http_status": result.get("chat_http_status"),
        "chat_answer_characters": len(chat.get("answer", "")),
        "chat_tool_names": [item.get("tool_name") for item in chat.get("tool_trace", [])],
        "chat_source_count": len(chat.get("sources", [])),
        "report_http_status": result.get("report_http_status"),
        "report_mode": result.get("report_job", {}).get("report_mode"),
        "report_status": result.get("report_job", {}).get("status"),
        "pdf_path": result.get("pdf_path"),
        "result_path": str((args.output_dir / "result.json").resolve()),
    }, ensure_ascii=True))
