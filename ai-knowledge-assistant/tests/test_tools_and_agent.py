from app.schemas.knowledge import ChatRequest
from app.services.agent import run_assistant_turn
from app.services.ingest import ingest_document_content
from app.services.tools import calculate_or_aggregate


def test_safe_calculator_and_aggregation():
    assert calculate_or_aggregate("12 * 8 + 4")["result"] == 100.0
    assert calculate_or_aggregate("sum([10, 20, 30])")["result"] == 60.0
    assert calculate_or_aggregate("avg([10, 20])")["result"] == 15.0


def test_agent_multi_turn_and_abstention(db_session):
    ingest_document_content(
        db_session,
        title="Backend Runbook",
        filename="runbook.txt",
        raw_bytes=b"Service health check endpoint is GET /health returning status ok.",
        content_type="text/plain",
    )

    turn1 = run_assistant_turn(
        db_session,
        ChatRequest(query="What is the service health check endpoint?", top_k=3),
    )
    assert turn1.conversation_id is not None
    assert len(turn1.tool_calls) >= 1
    assert turn1.tool_calls[0].tool_name == "search_knowledge_base"
    assert "/health" in turn1.answer

    turn2 = run_assistant_turn(
        db_session,
        ChatRequest(
            query="What is the secret quantum launch code from Mars?",
            conversation_id=turn1.conversation_id,
            top_k=3,
        ),
    )
    assert turn2.conversation_id == turn1.conversation_id
    assert "no direct evidence" in turn2.answer.lower() or "missing" in turn2.answer.lower()
