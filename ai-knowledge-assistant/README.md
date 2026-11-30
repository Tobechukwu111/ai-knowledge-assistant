# AI Knowledge Assistant (Grounded RAG + Structured Tool Calling + Evals)

A modular, production-structured **AI Knowledge Assistant** built with **FastAPI**, **Pydantic v2**, **SQLAlchemy 2.0**, **PostgreSQL**, **pytest**, an **evaluation suite**, and **Streamlit**.

## Architecture & Design Choices

### 1. Document Ingestion & Overlapping Chunking (`app/services/ingest.py`)
- Supports `.txt`, `.md`, `.pdf` (via `pypdf` with page numbers), `.csv`, and `.json`.
- Splits extracted text into overlapping character/word-aware chunks (`CHUNK_SIZE_CHARS`, `CHUNK_OVERLAP_CHARS`), preserving source filename, page number (when available), section/row metadata, and chunk index.
- Uses `CREATE TABLE IF NOT EXISTS` + `pgvector` detection on startup so it works with `pgvector` (`vector` column + cosine distance) or standard PostgreSQL (`JSON` embedding array + Python/SQL cosine scoring) with zero friction.

### 2. Grounded RAG & Strict Citations (`app/services/embeddings.py`, `app/services/retriever.py`, `app/services/llm.py`)
- Embeds chunks and queries via `local_hash` (deterministic offline embeddings), `ollama`, `openai`, or `gemini`.
- Combines vector cosine similarity with keyword/token overlap (`hybrid` / `vector` / `keyword` modes selectable in the UI and retriever) and returns similarity scores alongside `[Doc Title, p.X / chunk #Y]` citations.
- Enforces grounding instructions: answers strictly from retrieved chunks, cites inline sources, and explicitly states when information is missing rather than fabricating answers.

### 3. Structured Tool Calling (`app/services/tools.py`, `app/services/agent.py`)
- Exposes three structured tools with JSON/Pydantic schemas and recorded execution traces (`tool`, `arguments`, `output_summary`, `latency_ms`):
  1. `search_knowledge_base(query, top_k, document_filter, mode)`
  2. `get_document_summary(document_query)`
  3. `calculate_or_aggregate(expression)` (safe AST arithmetic + list aggregation like `sum([...])`, `avg([...])`, `min([...])`, `max([...])`)
- Selects tools based on intent/query structure and multi-turn conversation context, returning full citations, tool call traces, and latency metrics.

### 4. Evaluation Harness (`evals/run_eval.py`, `evals/sample_dataset.json`)
- Evaluates:
  - **Retrieval hit rate** against expected document titles / topic keywords
  - **Answer grounding / faithfulness** against retrieved context and expected answers
  - **Tool selection accuracy** (`search_knowledge_base`, `get_document_summary`, `calculate_or_aggregate`, or `none`)
  - **Abstention / unanswerable handling** on out-of-scope questions

## Quick Start

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env

# Start FastAPI
uvicorn app.main:app --reload

# In a second terminal, start Streamlit UI
streamlit run frontend/app.py

# Run pytest suite
pytest -v

# Run evaluation suite (with FastAPI running or standalone)
python -m evals.run_eval
