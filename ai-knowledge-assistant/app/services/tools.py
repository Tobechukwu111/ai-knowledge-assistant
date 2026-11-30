import ast
import math
import operator
import re
import time
from typing import Any
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import settings
from app.models.knowledge import Document, DocumentChunk
from app.schemas.knowledge import CitationOut, SearchMode, ToolCallTraceOut
from app.services.retriever import retrieve_chunks

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "search_knowledge_base",
        "description": "Search ingested documents for relevant passages with source citations.",
        "parameters": {
            "query": "string",
            "top_k": "integer",
            "document_filter": "optional string",
            "mode": "hybrid | vector | keyword",
        },
    },
    {
        "name": "get_document_summary",
        "description": "Retrieve metadata, chunk count, and opening sections of a specific document.",
        "parameters": {"document_query": "string"},
    },
    {
        "name": "calculate_or_aggregate",
        "description": "Safely evaluate arithmetic expressions or aggregate numeric lists (sum, avg, min, max, count).",
        "parameters": {"expression": "string"},
    },
]

_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return _ALLOWED_UNARYOPS[type(node.op)](_eval_ast_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("Division by zero.")
        return _ALLOWED_BINOPS[type(node.op)](left, right)
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def calculate_or_aggregate(expression: str) -> dict[str, Any]:
    """Safe math and list aggregation tool without `eval`."""
    expr = expression.strip()
    agg_match = re.match(r"^(sum|avg|mean|min|max|count)\s*\(\s*\[([^\]]+)\]\s*\)$", expr, re.IGNORECASE)
    if agg_match:
        fn_name = agg_match.group(1).lower()
        nums = [float(x.strip()) for x in agg_match.group(2).split(",") if x.strip()]
        if not nums:
            raise ValueError("Empty number list.")
        if fn_name == "sum":
            val = sum(nums)
        elif fn_name in {"avg", "mean"}:
            val = sum(nums) / len(nums)
        elif fn_name == "min":
            val = min(nums)
        elif fn_name == "max":
            val = max(nums)
        else:
            val = float(len(nums))
        return {"expression": expr, "result": round(val, 6) if not math.isinf(val) else val}

    parsed = ast.parse(expr, mode="eval")
    result = _eval_ast_node(parsed.body)
    return {"expression": expr, "result": round(result, 6)}


def get_document_summary(db: Session, document_query: str) -> dict[str, Any]:
    pattern = f"%{document_query.strip()}%"
    doc = db.scalar(
        select(Document).where(
            (Document.title.ilike(pattern)) | (Document.filename.ilike(pattern))
        )
    )
    if not doc:
        return {"found": False, "query": document_query, "summary": "No matching document found."}

    chunks = list(
        db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == doc.id)
            .order_by(DocumentChunk.chunk_index.asc())
            .limit(3)
        ).all()
    )
    total_chunks = db.scalar(
        select(func.count(DocumentChunk.id)).where(DocumentChunk.document_id == doc.id)
    ) or 0

    excerpts = [c.content[:220] + ("..." if len(c.content) > 220 else "") for c in chunks]
    return {
        "found": True,
        "document_id": doc.id,
        "title": doc.title,
        "filename": doc.filename,
        "content_type": doc.content_type,
        "chunk_count": total_chunks,
        "metadata": doc.metadata_json,
        "excerpts": excerpts,
    }


def execute_tool(
    db: Session,
    *,
    tool_name: str,
    arguments: dict[str, Any],
) -> tuple[Any, list[CitationOut], ToolCallTraceOut]:
    t0 = time.perf_counter()
    citations: list[CitationOut] = []

    if tool_name == "search_knowledge_base":
        q = str(arguments.get("query", ""))
        top_k = int(arguments.get("top_k", settings.default_top_k))
        doc_filter = arguments.get("document_filter")
        mode: SearchMode = arguments.get("mode", "hybrid")
        citations = retrieve_chunks(db, query=q, top_k=top_k, document_filter=doc_filter, mode=mode)
        output: Any = [c.model_dump() for c in citations]
        summary = f"Retrieved {len(citations)} chunk(s) for '{q}'."
    elif tool_name == "get_document_summary":
        doc_q = str(arguments.get("document_query", ""))
        output = get_document_summary(db, doc_q)
        summary = (
            f"Loaded summary for '{output['title']}' ({output['chunk_count']} chunks)."
            if output.get("found")
            else f"No document matched '{doc_q}'."
        )
    elif tool_name == "calculate_or_aggregate":
        expr = str(arguments.get("expression", ""))
        output = calculate_or_aggregate(expr)
        summary = f"Evaluated {expr} = {output['result']}."
    else:
        raise ValueError(f"Unknown tool: {tool_name}")

    elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))
    trace = ToolCallTraceOut(
        tool_name=tool_name,
        arguments=arguments,
        output_summary=summary,
        latency_ms=elapsed_ms,
    )
    return output, citations, trace
