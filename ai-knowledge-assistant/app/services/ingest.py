import csv
import io
import json
from typing import Any
from pypdf import PdfReader
from sqlalchemy.orm import Session

from app.config import settings
from app.models.knowledge import Document, DocumentChunk
from app.services.embeddings import embed_texts


def extract_segments_from_bytes(
    raw_bytes: bytes, filename: str, content_type: str = ""
) -> list[tuple[str, dict[str, Any]]]:
    """
    Extracts `(text, metadata)` segments from `.txt`, `.md`, `.pdf`, `.csv`, or `.json`.
    Preserves page numbers for PDFs and row/section context for structured files.
    """
    lower_name = filename.lower()

    if lower_name.endswith(".pdf") or "pdf" in content_type.lower():
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages: list[tuple[str, dict[str, Any]]] = []
        for idx, page in enumerate(reader.pages, start=1):
            txt = (page.extract_text() or "").strip()
            if txt:
                pages.append((txt, {"page_number": idx, "source_type": "pdf"}))
        return pages or [(raw_bytes.decode("utf-8", errors="ignore"), {"page_number": 1, "source_type": "pdf"})]

    if lower_name.endswith(".csv") or "csv" in content_type.lower():
        text_data = raw_bytes.decode("utf-8", errors="ignore")
        reader = csv.DictReader(io.StringIO(text_data))
        rows: list[tuple[str, dict[str, Any]]] = []
        for row_idx, row in enumerate(reader, start=1):
            formatted = "; ".join(f"{k}: {v}" for k, v in row.items() if v is not None)
            if formatted.strip():
                rows.append((formatted, {"row_number": row_idx, "source_type": "csv"}))
        return rows or [(text_data, {"source_type": "csv"})]

    if lower_name.endswith(".json") or "json" in content_type.lower():
        text_data = raw_bytes.decode("utf-8", errors="ignore")
        try:
            parsed = json.loads(text_data)
            pretty = json.dumps(parsed, indent=2)
            return [(pretty, {"source_type": "json"})]
        except Exception:
            return [(text_data, {"source_type": "json"})]

    text_data = raw_bytes.decode("utf-8", errors="ignore")
    source_type = "markdown" if lower_name.endswith(".md") else "text"
    return [(text_data, {"source_type": source_type})]


def chunk_text(
    text: str,
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[str]:
    """Splits text into overlapping chunks without dropping trailing text."""
    size = chunk_size or settings.chunk_size_chars
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap_chars
    if overlap >= size:
        overlap = max(0, size // 4)

    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(1, size - overlap)
    while start < len(cleaned):
        end = min(len(cleaned), start + size)
        segment = cleaned[start:end].strip()
        if segment:
            chunks.append(segment)
        if end >= len(cleaned):
            break
        start += step
    return chunks


def ingest_document_content(
    db: Session,
    *,
    title: str,
    filename: str,
    raw_bytes: bytes,
    content_type: str = "text/plain",
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> Document:
    segments = extract_segments_from_bytes(raw_bytes, filename, content_type)

    doc_meta = {"filename": filename, **(extra_metadata or {})}
    doc = Document(
        title=title,
        filename=filename,
        content_type=content_type or "text/plain",
        status="indexed",
        metadata_json=doc_meta,
    )
    db.add(doc)
    db.flush()

    chunk_specs: list[tuple[str, dict[str, Any]]] = []
    for seg_text, seg_meta in segments:
        for part in chunk_text(seg_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            meta = {"filename": filename, "title": title, **seg_meta}
            chunk_specs.append((part, meta))

    embeddings = embed_texts([c[0] for c in chunk_specs])

    for idx, ((content_str, meta), emb) in enumerate(zip(chunk_specs, embeddings)):
        token_est = max(1, len(content_str.split()))
        db.add(
            DocumentChunk(
                document_id=doc.id,
                chunk_index=idx,
                content=content_str,
                token_count=token_est,
                metadata_json=meta,
                embedding=emb,
            )
        )

    db.commit()
    db.refresh(doc)
    return doc
