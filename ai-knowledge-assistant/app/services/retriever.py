import re
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.config import settings
from app.models.knowledge import Document, DocumentChunk
from app.schemas.knowledge import CitationOut, SearchMode
from app.services.embeddings import cosine_similarity, embed_query


def _keyword_score(query: str, content: str, title: str) -> float:
    q_terms = {t for t in re.findall(r"[a-z0-9_]+", query.lower()) if len(t) > 1}
    if not q_terms:
        return 0.0
    haystack = f"{title.lower()} {content.lower()}"
    matches = sum(1 for term in q_terms if term in haystack)
    return min(1.0, matches / len(q_terms))


def retrieve_chunks(
    db: Session,
    *,
    query: str,
    top_k: int | None = None,
    document_filter: str | None = None,
    mode: SearchMode = "hybrid",
) -> list[CitationOut]:
    k = top_k or settings.default_top_k
    stmt = select(DocumentChunk).join(Document).options(joinedload(DocumentChunk.document))

    if document_filter and document_filter.strip():
        pattern = f"%{document_filter.strip()}%"
        stmt = stmt.where(
            (Document.title.ilike(pattern)) | (Document.filename.ilike(pattern))
        )

    chunks = list(db.scalars(stmt).all())
    if not chunks:
        return []

    query_vec = embed_query(query) if mode in {"hybrid", "vector"} else []

    scored: list[tuple[float, DocumentChunk]] = []
    for ch in chunks:
        doc_title = ch.document.title if ch.document else "Document"
        vec_sim = cosine_similarity(query_vec, ch.embedding or []) if mode in {"hybrid", "vector"} else 0.0
        kw_sim = _keyword_score(query, ch.content, doc_title) if mode in {"hybrid", "keyword"} else 0.0

        if mode == "vector":
            score = vec_sim
        elif mode == "keyword":
            score = kw_sim
        else:
            score = round(0.65 * vec_sim + 0.35 * kw_sim, 4)

        scored.append((score, ch))

    scored.sort(key=lambda item: item[0], reverse=True)
    top_items = scored[:k]

    citations: list[CitationOut] = []
    for score, ch in top_items:
        doc = ch.document
        page_num = ch.metadata_json.get("page_number") if isinstance(ch.metadata_json, dict) else None
        page_part = f", p.{page_num}" if page_num else ""
        label = f"[{doc.title if doc else 'Doc'}{page_part} / chunk #{ch.chunk_index}]"
        snippet = ch.content[:260] + ("..." if len(ch.content) > 260 else "")
        citations.append(
            CitationOut(
                document_id=ch.document_id,
                document_title=doc.title if doc else "Unknown Document",
                filename=doc.filename if doc else "unknown",
                chunk_id=ch.id,
                chunk_index=ch.chunk_index,
                page_number=page_num,
                score=round(float(score), 4),
                snippet=snippet,
                citation_label=label,
            )
        )
    return citations
