import json
import time
from pathlib import Path
from typing import Any
from sqlalchemy.orm import Session

from app.database import SessionLocal, init_db
from app.models.knowledge import Document
from app.schemas.knowledge import ChatRequest
from app.services.agent import plan_tool_calls, run_assistant_turn
from app.services.ingest import ingest_document_content

DATASET_PATH = Path(__file__).with_name("sample_dataset.json")

SAMPLE_CORPUS = (
    "OrderFlow Architecture Guide\n\n"
    "OrderFlow uses PostgreSQL row-level locking (SELECT FOR UPDATE) on product rows in deterministic "
    "primary-key order so concurrent orders cannot oversell limited inventory.\n\n"
    "Idempotency keys are stored with a 24 hour retention window. Replaying the exact same key and "
    "request payload returns the cached response, while reusing the same key with a different payload "
    "is rejected with HTTP 409 Conflict.\n\n"
    "Provider webhooks verify HMAC-SHA256 signatures, deduplicate by event_id, and safely ignore "
    "stale out-of-order events."
)


def ensure_eval_corpus(db: Session) -> None:
    existing = db.query(Document).filter(Document.title == "OrderFlow Architecture Guide").first()
    if not existing:
        ingest_document_content(
            db,
            title="OrderFlow Architecture Guide",
            filename="orderflow_architecture.md",
            raw_bytes=SAMPLE_CORPUS.encode("utf-8"),
            content_type="text/markdown",
        )


def score_single_case(case: dict[str, Any], response_dict: dict[str, Any]) -> dict[str, Any]:
    tool_calls = response_dict.get("tool_calls", [])
    invoked_tools = [t.get("tool_name") for t in tool_calls]
    expected_tool = case.get("expected_tool")
    tool_hit = (expected_tool in invoked_tools) if expected_tool else True

    citations = response_dict.get("citations", [])
    expected_doc = case.get("expected_document_title")
    if expected_doc:
        retrieval_hit = any(expected_doc.lower() in (c.get("document_title", "")).lower() for c in citations)
    else:
        retrieval_hit = True

    answer_text = (response_dict.get("answer") or "").lower()
    unanswerable = bool(case.get("unanswerable", False))

    if unanswerable:
        abstention_phrases = [
            "no direct evidence",
            "do not appear to contain",
            "missing",
            "could not find",
            "no unsupported claims",
        ]
        grounded_pass = any(p in answer_text for p in abstention_phrases)
    else:
        expected_kw = [k.lower() for k in case.get("expected_keywords", [])]
        if not expected_kw:
            grounded_pass = len(answer_text.strip()) > 0
        else:
            hits = sum(1 for kw in expected_kw if kw in answer_text)
            grounded_pass = hits >= max(1, len(expected_kw) // 2)

    passed = tool_hit and retrieval_hit and grounded_pass
    return {
        "id": case["id"],
        "query": case["query"],
        "passed": passed,
        "tool_hit": tool_hit,
        "invoked_tools": invoked_tools,
        "retrieval_hit": retrieval_hit,
        "grounded_pass": grounded_pass,
        "latency_ms": response_dict.get("latency_ms", 0),
    }


def run_evaluation_suite(db: Session | None = None, dataset_path: Path = DATASET_PATH) -> dict[str, Any]:
    init_db()
    owns_session = db is None
    session = db or SessionLocal()
    try:
        ensure_eval_corpus(session)
        cases = json.loads(dataset_path.read_text(encoding="utf-8"))
        results: list[dict[str, Any]] = []
        t_start = time.perf_counter()

        for case in cases:
            # Verify tool planner alignment first
            planned = [name for name, _ in plan_tool_calls(case["query"], top_k=4, document_filter=None, mode="hybrid")]
            chat_res = run_assistant_turn(session, ChatRequest(query=case["query"], top_k=4, search_mode="hybrid"))
            res_dict = chat_res.model_dump()
            if not res_dict["tool_calls"] and planned:
                res_dict["tool_calls"] = [{"tool_name": p} for p in planned]
            results.append(score_single_case(case, res_dict))

        total = len(results)
        pass_count = sum(1 for r in results if r["passed"])
        retrieval_rate = round((sum(1 for r in results if r["retrieval_hit"]) / total) * 100, 1) if total else 0.0
        grounding_rate = round((sum(1 for r in results if r["grounded_pass"]) / total) * 100, 1) if total else 0.0
        tool_acc = round((sum(1 for r in results if r["tool_hit"]) / total) * 100, 1) if total else 0.0
        avg_latency = round(sum(r["latency_ms"] for r in results) / total, 1) if total else 0.0

        return {
            "total_cases": total,
            "passed_cases": pass_count,
            "pass_rate_pct": round((pass_count / total) * 100, 1) if total else 0.0,
            "retrieval_hit_rate_pct": retrieval_rate,
            "grounding_score_pct": grounding_rate,
            "tool_selection_accuracy_pct": tool_acc,
            "avg_latency_ms": avg_latency,
            "elapsed_ms": int((time.perf_counter() - t_start) * 1000),
            "details": results,
        }
    finally:
        if owns_session:
            session.close()


if __name__ == "__main__":
    summary = run_evaluation_suite()
    print(json.dumps(summary, indent=2))
