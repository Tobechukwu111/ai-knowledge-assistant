from evals.run_eval import run_evaluation_suite


def test_documents_crud_and_chat_endpoint(client):
    ing = client.post(
        "/documents/ingest-text",
        json={
            "title": "API Spec",
            "filename": "api_spec.md",
            "content": "Rate limit is 120 requests per minute per client token.",
        },
    )
    assert ing.status_code == 201
    doc_id = ing.json()["id"]
    assert ing.json()["chunk_count"] >= 1

    chunks_resp = client.get(f"/documents/{doc_id}/chunks")
    assert chunks_resp.status_code == 200
    assert len(chunks_resp.json()) >= 1

    chat_resp = client.post("/chat/", json={"query": "What is the rate limit?", "top_k": 3})
    assert chat_resp.status_code == 200
    body = chat_resp.json()
    assert "120" in body["answer"]
    assert len(body["tool_calls"]) >= 1

    del_resp = client.delete(f"/documents/{doc_id}")
    assert del_resp.status_code == 204


def test_evaluation_suite_runs_and_scores(db_session):
    summary = run_evaluation_suite(db=db_session)
    assert summary["total_cases"] == 4
    assert summary["pass_rate_pct"] >= 75.0
