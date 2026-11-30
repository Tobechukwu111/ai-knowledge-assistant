from app.services.ingest import chunk_text, ingest_document_content
from app.services.retriever import retrieve_chunks


def test_chunking_with_overlap():
    sample = " ".join([f"Sentence{i}" for i in range(120)])
    chunks = chunk_text(sample, chunk_size=120, chunk_overlap=30)
    assert len(chunks) >= 2
    assert all(len(c) > 0 for c in chunks)


def test_ingest_and_retrieve_citations(db_session):
    doc = ingest_document_content(
        db_session,
        title="Vector Search Notes",
        filename="vector_notes.md",
        raw_bytes=b"Cosine similarity compares angle between embedding vectors in high-dimensional space.",
        content_type="text/markdown",
    )
    assert doc.id is not None

    results = retrieve_chunks(db_session, query="cosine similarity embedding vectors", top_k=3)
    assert len(results) >= 1
    assert results[0].document_title == "Vector Search Notes"
    assert results[0].citation_label.startswith("[Vector Search Notes")
