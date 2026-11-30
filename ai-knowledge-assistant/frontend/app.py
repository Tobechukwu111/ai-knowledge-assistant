import os
import httpx
import pandas as pd
import streamlit as st

API_BASE = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="AI Knowledge Assistant",
    page_icon="🧠",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.1rem; padding-bottom: 2rem; }
    .top-nav {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: #0f172a;
        color: #f8fafc;
        padding: 12px 18px;
        border-radius: 10px;
        margin-bottom: 14px;
    }
    .nav-brand { font-weight: 700; font-size: 1.05rem; letter-spacing: -0.01em; }
    .nav-pill {
        background: #1e293b;
        color: #93c5fd;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .chunk-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #3b82f6;
        border-radius: 8px;
        padding: 10px 12px;
        margin-bottom: 10px;
        color: #0f172a;
        font-size: 0.86rem;
    }
    .answer-panel {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 16px 18px;
        color: #0f172a;
        margin-bottom: 12px;
    }
    .ref-item {
        background: #f1f5f9;
        border-radius: 6px;
        padding: 8px 10px;
        margin-bottom: 6px;
        font-size: 0.84rem;
        color: #1e293b;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Top Navigation Bar
st.markdown(
    """
    <div class="top-nav">
        <div class="nav-brand">🧠 AI Knowledge Assistant — Grounded RAG & Tool Workspace</div>
        <div class="nav-pill">Citations • Tool Trace • Evals</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "conversation_id" not in st.session_state:
    st.session_state["conversation_id"] = None
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "latest_citations" not in st.session_state:
    st.session_state["latest_citations"] = []
if "latest_tool_calls" not in st.session_state:
    st.session_state["latest_tool_calls"] = []
if "latest_answer" not in st.session_state:
    st.session_state["latest_answer"] = ""


def api_get(path: str):
    with httpx.Client(base_url=API_BASE, timeout=20.0) as client:
        r = client.get(path)
        r.raise_for_status()
        return r.json()


def api_post(path: str, payload: dict):
    with httpx.Client(base_url=API_BASE, timeout=30.0) as client:
        return client.post(path, json=payload)


try:
    documents = api_get("/documents/")
except Exception as exc:
    st.error(f"Cannot connect to FastAPI backend at `{API_BASE}`. Start Uvicorn first.\n\n{exc}")
    st.stop()

# Search Bar & Mode Toggles directly under top bar
s_col1, s_col2, s_col3, s_col4 = st.columns([3, 1.2, 1.3, 0.9])
with s_col1:
    workspace_query = st.text_input(
        "Ask or Search Knowledge Base",
        placeholder="Ask a grounded question, request a document summary, or run sum([10, 20, 30])...",
        label_visibility="collapsed",
    )
with s_col2:
    search_mode = st.selectbox("Retrieval Mode", ["hybrid", "vector", "keyword"])
with s_col3:
    doc_titles = ["All Documents"] + [d["title"] for d in documents]
    selected_doc_filter = st.selectbox("Source Filter", doc_titles)
with s_col4:
    top_k = st.number_input("Top-K", min_value=1, max_value=10, value=4)

tab_workspace, tab_ingest, tab_evals = st.tabs(
    ["💬 RAG Workspace & Chat", "📚 Knowledge Base & Ingestion", "🧪 Eval & Diagnostics"]
)

# ==============================================================================
# TAB 1: TWO-COLUMN RAG WORKSPACE + CHAT
# ==============================================================================
with tab_workspace:
    col_left, col_right = st.columns([1.05, 1.35], gap="large")

    # Left Column: Source Documents & Retrieved Document Chunks
    with col_left:
        st.subheader("📄 Source Documents & Chunks")
        st.caption(f"{len(documents)} indexed document(s) available")
        for d in documents:
            st.markdown(f"- **{d['title']}** (`{d['filename']}`) — *{d['chunk_count']} chunks*")

        st.divider()
        st.markdown("#### Retrieved Document Chunks")
        active_citations = st.session_state["latest_citations"]
        if not active_citations:
            st.info("Submit a question or chat message to inspect retrieved chunks and similarity scores.")
        else:
            for c in active_citations:
                st.markdown(
                    f"""
                    <div class="chunk-card">
                        <strong>{c['citation_label']}</strong> — Score: <code>{c['score']}</code><br/>
                        <span>{c['snippet']}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # Right Column: Cited AI-Generated Answer, References & Conversational Chat
    with col_right:
        st.subheader("✨ Cited AI-Generated Answer & References")

        trigger_btn = st.button("Run Grounded Query", type="primary")
        prompt_input = st.chat_input("Continue the conversation...")

        query_to_run = prompt_input or (workspace_query if trigger_btn and workspace_query.strip() else None)

        if query_to_run:
            doc_filter_val = None if selected_doc_filter == "All Documents" else selected_doc_filter
            resp = api_post(
                "/chat/",
                {
                    "query": query_to_run,
                    "conversation_id": st.session_state["conversation_id"],
                    "top_k": int(top_k),
                    "document_filter": doc_filter_val,
                    "search_mode": search_mode,
                },
            )
            if resp.status_code == 200:
                data = resp.json()
                st.session_state["conversation_id"] = data["conversation_id"]
                st.session_state["latest_answer"] = data["answer"]
                st.session_state["latest_citations"] = data["citations"]
                st.session_state["latest_tool_calls"] = data["tool_calls"]
                st.session_state["chat_history"].append({"role": "user", "content": query_to_run})
                st.session_state["chat_history"].append(
                    {
                        "role": "assistant",
                        "content": data["answer"],
                        "citations": data["citations"],
                        "tool_calls": data["tool_calls"],
                        "latency_ms": data["latency_ms"],
                    }
                )
                st.rerun()
            else:
                st.error(f"Chat error ({resp.status_code}): {resp.text}")

        if st.session_state["latest_answer"]:
            st.markdown(
                f'<div class="answer-panel">{st.session_state["latest_answer"]}</div>',
                unsafe_allow_html=True,
            )

        if st.session_state["latest_citations"]:
            st.markdown("**References**")
            for c in st.session_state["latest_citations"]:
                st.markdown(
                    f'<div class="ref-item"><b>{c["citation_label"]}</b> • File: <code>{c["filename"]}</code> • Similarity: <code>{c["score"]}</code></div>',
                    unsafe_allow_html=True,
                )

        if st.session_state["latest_tool_calls"]:
            with st.expander("🛠️ Tool Calls & Execution Trace", expanded=True):
                for tc in st.session_state["latest_tool_calls"]:
                    st.write(f"**Tool:** `{tc['tool_name']}` ({tc['latency_ms']} ms)")
                    st.json({"arguments": tc["arguments"], "output_summary": tc["output_summary"]})

        st.divider()
        st.markdown("#### Conversation Thread")
        for msg in st.session_state["chat_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("latency_ms") is not None:
                    st.caption(f"Latency: {msg['latency_ms']} ms")

# ==============================================================================
# TAB 2: KNOWLEDGE BASE & INGESTION
# ==============================================================================
with tab_ingest:
    c_up, c_txt = st.columns(2)

    with c_up:
        st.subheader("📤 Upload Document (.txt, .md, .pdf, .csv, .json)")
        with st.form("upload_doc_form"):
            up_file = st.file_uploader("Choose File", type=["txt", "md", "pdf", "csv", "json"])
            up_title = st.text_input("Document Title (optional)")
            if st.form_submit_button("Ingest File", type="primary"):
                if up_file is None:
                    st.warning("Select a file first.")
                else:
                    with httpx.Client(base_url=API_BASE, timeout=30.0) as client:
                        r = client.post(
                            "/documents/upload",
                            files={"file": (up_file.name, up_file.getvalue(), up_file.type or "application/octet-stream")},
                            data={"title": up_title} if up_title.strip() else {},
                        )
                    if r.status_code == 201:
                        st.success(f"Indexed '{r.json()['title']}' ({r.json()['chunk_count']} chunks).")
                        st.rerun()
                    else:
                        st.error(r.text)

    with c_txt:
        st.subheader("📝 Ingest Raw Text / Markdown")
        with st.form("ingest_text_form"):
            raw_title = st.text_input("Title", value="Engineering Note")
            raw_content = st.text_area("Content", height=140)
            if st.form_submit_button("Ingest Text"):
                r = api_post(
                    "/documents/ingest-text",
                    {"title": raw_title, "filename": "note.md", "content": raw_content},
                )
                if r.status_code == 201:
                    st.success(f"Indexed '{r.json()['title']}' ({r.json()['chunk_count']} chunks).")
                    st.rerun()
                else:
                    st.error(r.text)

    st.divider()
    st.subheader("🗂️ Indexed Documents & Chunk Inspector")
    if documents:
        st.dataframe(pd.DataFrame(documents), use_container_width=True)
        doc_map = {f"#{d['id']} — {d['title']} ({d['chunk_count']} chunks)": d["id"] for d in documents}
        chosen_doc_label = st.selectbox("Inspect or Delete Document", list(doc_map.keys()))
        chosen_doc_id = doc_map[chosen_doc_label]

        b1, b2 = st.columns([1, 5])
        with b1:
            if st.button("Delete Document"):
                with httpx.Client(base_url=API_BASE, timeout=15.0) as client:
                    dr = client.delete(f"/documents/{chosen_doc_id}")
                if dr.status_code == 204:
                    st.success("Document deleted.")
                    st.rerun()
                else:
                    st.error(dr.text)

        chunks_list = api_get(f"/documents/{chosen_doc_id}/chunks")
        if chunks_list:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "chunk_index": ch["chunk_index"],
                            "token_count": ch["token_count"],
                            "metadata": ch["metadata_json"],
                            "content": ch["content"],
                        }
                        for ch in chunks_list
                    ]
                ),
                use_container_width=True,
            )
    else:
        st.info("No documents ingested yet.")

# ==============================================================================
# TAB 3: EVAL & DIAGNOSTICS
# ==============================================================================
with tab_evals:
    st.subheader("🧪 Evaluation Harness & Diagnostics")
    if st.button("Run Evaluation Suite Now", type="primary"):
        from evals.run_eval import run_evaluation_suite

        with st.spinner("Running evaluation test cases..."):
            eval_summary = run_evaluation_suite()
        st.session_state["last_eval_summary"] = eval_summary

    summary = st.session_state.get("last_eval_summary")
    if summary:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Pass Rate", f"{summary['pass_rate_pct']}%")
        m2.metric("Retrieval Hit Rate", f"{summary['retrieval_hit_rate_pct']}%")
        m3.metric("Grounding Score", f"{summary['grounding_score_pct']}%")
        m4.metric("Tool Selection Acc.", f"{summary['tool_selection_accuracy_pct']}%")

        st.dataframe(pd.DataFrame(summary.get("details", [])), use_container_width=True)
    else:
        st.info("Click 'Run Evaluation Suite Now' or run `python -m evals.run_eval` in your terminal to compute metrics.")
