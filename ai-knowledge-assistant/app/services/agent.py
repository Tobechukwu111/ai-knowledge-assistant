import re
import time
from sqlalchemy.orm import Session

from app.models.knowledge import Conversation, Message
from app.schemas.knowledge import ChatRequest, ChatResponse, CitationOut, ToolCallTraceOut
from app.services.llm import generate_grounded_answer
from app.services.tools import execute_tool


def plan_tool_calls(query: str, *, top_k: int, document_filter: str | None, mode: str) -> list[tuple[str, dict]]:
    """
    Selects structured tool calls based on query semantics:
    - Summary/overview requests -> `get_document_summary` (+ KB search when needed)
    - Explicit arithmetic/aggregation expressions -> `calculate_or_aggregate`
    - Default factual/document questions -> `search_knowledge_base`
    """
    q_lower = query.lower().strip()
    planned: list[tuple[str, dict]] = []

    # Check for explicit math / aggregation expression
    agg_match = re.search(
        r"\b(sum|avg|mean|min|max|count)\s*\(\s*\[[^\]]+\]\s*\)", query, re.IGNORECASE
    )
    math_expr_match = re.search(r"([-+]?\d+(?:\.\d+)?(?:\s*[\+\-\*/\^]\s*[-+]?\d+(?:\.\d+)?)+)", query)
    if agg_match:
        planned.append(("calculate_or_aggregate", {"expression": agg_match.group(0)}))
    elif math_expr_match and any(k in q_lower for k in ["calculate", "compute", "what is", "equals", "total", "math"]):
        expr = math_expr_match.group(1).replace("^", "**")
        planned.append(("calculate_or_aggregate", {"expression": expr}))

    # Check for document summary intent
    summary_match = re.search(
        r"(?:summary|summarize|overview|about document)\s+(?:of\s+|for\s+)?['\"]?([a-zA-Z0-9_\-\s\.]+?)['\"]?$",
        query.strip(),
        re.IGNORECASE,
    )
    if summary_match:
        doc_target = summary_match.group(1).strip()
        planned.append(("get_document_summary", {"document_query": doc_target}))

    if not planned or (summary_match is not None and len(planned) == 1):
        planned.append(
            (
                "search_knowledge_base",
                {
                    "query": query,
                    "top_k": top_k,
                    "document_filter": document_filter,
                    "mode": mode,
                },
            )
        )

    return planned


def run_assistant_turn(db: Session, request: ChatRequest) -> ChatResponse:
    start_ts = time.perf_counter()

    if request.conversation_id is not None:
        conv = db.get(Conversation, request.conversation_id)
        if not conv:
            conv = Conversation(title=request.query[:60])
            db.add(conv)
            db.flush()
    else:
        conv = Conversation(title=request.query[:60] or "Knowledge Session")
        db.add(conv)
        db.flush()

    history_rows = list(conv.messages)
    history_payload = [{"role": m.role, "content": m.content} for m in history_rows[-6:]]

    user_msg = Message(
        conversation_id=conv.id,
        role="user",
        content=request.query,
        citations_json=[],
        tool_calls_json=[],
    )
    db.add(user_msg)
    db.flush()

    # Carry forward document_filter from prior turn if omitted in follow-up
    effective_filter = request.document_filter
    if not effective_filter and history_rows:
        for prev in reversed(history_rows):
            if prev.citations_json:
                effective_filter = prev.citations_json[0].get("document_title")
                break

    planned_calls = plan_tool_calls(
        request.query,
        top_k=request.top_k,
        document_filter=request.document_filter,
        mode=request.search_mode,
    )

    all_citations: list[CitationOut] = []
    traces: list[ToolCallTraceOut] = []
    calc_output: dict | None = None

    for tool_name, args in planned_calls:
        out, cits, trace = execute_tool(db, tool_name=tool_name, arguments=args)
        traces.append(trace)
        if tool_name == "calculate_or_aggregate" and isinstance(out, dict):
            calc_output = out
        if cits:
            all_citations.extend(cits)

    # Fallback broad search if filtered search returned nothing
    if not all_citations and effective_filter and not calc_output:
        _, fallback_cits, fallback_trace = execute_tool(
            db,
            tool_name="search_knowledge_base",
            arguments={
                "query": request.query,
                "top_k": request.top_k,
                "document_filter": None,
                "mode": request.search_mode,
            },
        )
        traces.append(fallback_trace)
        all_citations.extend(fallback_cits)

    # Deduplicate citations by chunk_id while preserving highest score
    dedup_map: dict[int, CitationOut] = {}
    for c in all_citations:
        if c.chunk_id not in dedup_map or c.score > dedup_map[c.chunk_id].score:
            dedup_map[c.chunk_id] = c
    final_citations = sorted(dedup_map.values(), key=lambda x: x.score, reverse=True)[: request.top_k]

    answer = generate_grounded_answer(
        query=request.query,
        citations=final_citations,
        history=history_payload,
        calc_result=calc_output,
    )

    total_latency_ms = max(1, int((time.perf_counter() - start_ts) * 1000))

    assistant_msg = Message(
        conversation_id=conv.id,
        role="assistant",
        content=answer,
        citations_json=[c.model_dump() for c in final_citations],
        tool_calls_json=[t.model_dump() for t in traces],
        latency_ms=total_latency_ms,
    )
    db.add(assistant_msg)
    db.commit()
    db.refresh(assistant_msg)

    return ChatResponse(
        conversation_id=conv.id,
        message_id=assistant_msg.id,
        answer=answer,
        citations=final_citations,
        tool_calls=traces,
        latency_ms=total_latency_ms,
    )
