from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.knowledge import Document, DocumentChunk
from app.schemas.knowledge import (
    ChunkOut,
    DocumentIngestTextRequest,
    DocumentListItemOut,
    DocumentOut,
    SearchRequest,
    SearchResponse,
)
from app.services.ingest import ingest_document_content
from app.services.retriever import retrieve_chunks

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.get("/", response_model=list[DocumentListItemOut])
def list_documents(db: Session = Depends(get_db)):
    docs = list(db.scalars(select(Document).order_by(Document.id.desc())).all())
    count_rows = db.execute(
        select(DocumentChunk.document_id, func.count(DocumentChunk.id)).group_by(DocumentChunk.document_id)
    ).all()
    counts = {doc_id: cnt for doc_id, cnt in count_rows}

    return [
        DocumentListItemOut(
            id=d.id,
            title=d.title,
            filename=d.filename,
            content_type=d.content_type,
            status=d.status,
            metadata_json=d.metadata_json,
            chunk_count=counts.get(d.id, 0),
            created_at=d.created_at,
        )
        for d in docs
    ]


@router.post("/upload", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    chunk_size: int | None = Form(default=None),
    chunk_overlap: int | None = Form(default=None),
    db: Session = Depends(get_db),
):
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

    filename = file.filename or "uploaded_document.txt"
    doc_title = (title or filename.rsplit(".", 1)[0]).strip() or filename

    doc = ingest_document_content(
        db,
        title=doc_title,
        filename=filename,
        raw_bytes=raw_bytes,
        content_type=file.content_type or "application/octet-stream",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunk_cnt = db.scalar(select(func.count(DocumentChunk.id)).where(DocumentChunk.document_id == doc.id)) or 0
    return DocumentOut(
        id=doc.id,
        title=doc.title,
        filename=doc.filename,
        content_type=doc.content_type,
        status=doc.status,
        metadata_json=doc.metadata_json,
        created_at=doc.created_at,
        chunk_count=chunk_cnt,
    )


@router.post("/ingest-text", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
def ingest_text(payload: DocumentIngestTextRequest, db: Session = Depends(get_db)):
    doc = ingest_document_content(
        db,
        title=payload.title,
        filename=payload.filename,
        raw_bytes=payload.content.encode("utf-8"),
        content_type=payload.content_type,
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
        extra_metadata=payload.metadata,
    )
    chunk_cnt = db.scalar(select(func.count(DocumentChunk.id)).where(DocumentChunk.document_id == doc.id)) or 0
    return DocumentOut(
        id=doc.id,
        title=doc.title,
        filename=doc.filename,
        content_type=doc.content_type,
        status=doc.status,
        metadata_json=doc.metadata_json,
        created_at=doc.created_at,
        chunk_count=chunk_cnt,
    )


@router.get("/{document_id}/chunks", response_model=list[ChunkOut])
def get_document_chunks(document_id: int, db: Session = Depends(get_db)):
    doc = db.get(Document, document_id)
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return list(
        db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index.asc())
        ).all()
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: int, db: Session = Depends(get_db)):
    doc = db.get(Document, document_id)
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    db.delete(doc)
    db.commit()


@router.post("/search", response_model=SearchResponse)
def search_documents(payload: SearchRequest, db: Session = Depends(get_db)):
    results = retrieve_chunks(
        db,
        query=payload.query,
        top_k=payload.top_k,
        document_filter=payload.document_filter,
        mode=payload.mode,
    )
    return SearchResponse(query=payload.query, mode=payload.mode, results=results)
