import re
import httpx

from app.config import settings
from app.schemas.knowledge import CitationOut

GROUNDING_SYSTEM_PROMPT = """You are a grounded AI Knowledge Assistant.
Rules:
1. Answer ONLY using the provided retrieved context snippets and tool outputs.
2. Cite sources inline using their citation labels such as [Doc Title, p.X / chunk #Y].
3. If the provided context does not contain enough information to answer, state clearly that the information is missing from the indexed documents—never invent facts."""


def _extractive_grounded_answer(query: str, citations: list[CitationOut], calc_result: dict | None = None) -> str:
    parts: list[str] = []
    if calc_result is not None:
        parts.append(f"Calculation result for `{calc_result.get('expression')}`: **{calc_result.get('result')}**.")

    if not citations:
        if calc_result is None:
            return (
                "I could not find relevant information in the indexed knowledge base to answer this question. "
                "Please upload or ingest relevant documents first."
            )
        return "\n\n".join(parts)

    # Check token overlap to avoid over-claiming when retrieved chunks are unrelated
    q_terms = {w for w in re.findall(r"[a-z0-9_]+", query.lower()) if len(w) > 3}
    relevant = [c for c in citations if c.score > 0.05]
    if not relevant:
        return (
            "The indexed documents do not appear to contain information addressing this specific query. "
            "No unsupported claims have been made."
        )

    overlap_any = any(
        term in f"{c.document_title.lower()} {c.snippet.lower()}"
        for c in relevant
        for term in q_terms
    )
    if q_terms and not overlap_any and calc_result is None:
        return (
            "Based on the current knowledge base, there is no direct evidence answering your question. "
            f"Closest retrieved reference was {relevant[0].citation_label}, which does not cover the requested topic."
        )

    lines: list[str] = []
    for c in relevant[:3]:
        clean_snippet = c.snippet.replace("\n", " ").strip()
        lines.append(f"- {clean_snippet} {c.citation_label}")

    answer_body = "Based on the retrieved documents:\n" + "\n".join(lines)
    parts.append(answer_body)
    return "\n\n".join(parts)


def generate_grounded_answer(
    *,
    query: str,
    citations: list[CitationOut],
    history: list[dict[str, str]] | None = None,
    calc_result: dict | None = None,
) -> str:
    context_block = "\n\n".join(
        f"Source {c.citation_label} (score={c.score}):\n{c.snippet}" for c in citations
    ) or "No retrieved chunks."

    if calc_result is not None:
        context_block += f"\n\nTool Calculation: {calc_result}"

    provider = settings.llm_provider

    if provider == "ollama":
        try:
            messages = [{"role": "system", "content": GROUNDING_SYSTEM_PROMPT}]
            for h in (history or [])[-4:]:
                messages.append({"role": h["role"], "content": h["content"]})
            messages.append(
                {
                    "role": "user",
                    "content": f"Context:\n{context_block}\n\nQuestion: {query}",
                }
            )
            with httpx.Client(base_url=settings.ollama_base_url, timeout=30.0) as client:
                resp = client.post(
                    "/api/chat",
                    json={"model": settings.llm_model, "messages": messages, "stream": False},
                )
                resp.raise_for_status()
                return resp.json()["message"]["content"]
        except Exception:
            return _extractive_grounded_answer(query, citations, calc_result)

    if provider == "openai" and settings.openai_api_key:
        try:
            messages = [{"role": "system", "content": GROUNDING_SYSTEM_PROMPT}]
            for h in (history or [])[-4:]:
                messages.append({"role": h["role"], "content": h["content"]})
            messages.append(
                {
                    "role": "user",
                    "content": f"Context:\n{context_block}\n\nQuestion: {query}",
                }
            )
            with httpx.Client(base_url=settings.openai_base_url, timeout=30.0) as client:
                resp = client.post(
                    "/chat/completions",
                    headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                    json={"model": settings.llm_model, "messages": messages, "temperature": 0.1},
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"]
        except Exception:
            return _extractive_grounded_answer(query, citations, calc_result)

    if provider == "gemini" and settings.gemini_api_key:
        try:
            prompt = f"{GROUNDING_SYSTEM_PROMPT}\n\nContext:\n{context_block}\n\nQuestion: {query}"
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{settings.gemini_model}:generateContent?key={settings.gemini_api_key}"
            )
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(url, json={"contents": [{"parts": [{"text": prompt}]}]})
                resp.raise_for_status()
                candidates = resp.json().get("candidates", [])
                if candidates:
                    return candidates[0]["content"]["parts"][0]["text"]
        except Exception:
            return _extractive_grounded_answer(query, citations, calc_result)

    return _extractive_grounded_answer(query, citations, calc_result)
