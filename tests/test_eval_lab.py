"""Tests for Evaluation Lab Step 1: SQLite eval store, failure buckets, and API."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.core.embeddings import DeterministicHashEmbedder
from backend.core.eval_runner import (
    classify_retrieval_failure,
    reconstruct_pages_from_chunks,
)
from backend.core.eval_store import EvalStore
from backend.core.storage import SQLiteVectorStore
from backend.main import create_app
from backend.models import Chunk, EvalQuestion, EvalQuestionCreate, EvalQuestionUpdate, SearchResult
from tests.test_llm_citations import FakeLLM


def _chunk(doc: str, text: str, page_start: int = 1, page_end: int = 1, idx: int = 0) -> Chunk:
    return Chunk(
        id=f"{doc}-{idx}",
        document_id=f"id-{doc}",
        filename=doc,
        chunk_index=idx,
        text=text,
        word_count=len(text.split()),
        token_estimate=len(text.split()),
        page_start=page_start,
        page_end=page_end,
        char_start=0,
        char_end=len(text),
        chunk_hash=f"{idx:064x}",
        chunking_config="w160_o32",
    )


def test_reconstruct_pages_strips_overlapping_words() -> None:
    c0 = _chunk("a.txt", "one two three four five six", page_start=1, page_end=1, idx=0)
    c1 = _chunk("a.txt", "five six seven eight nine", page_start=1, page_end=1, idx=1)
    pages = reconstruct_pages_from_chunks([c0, c1])
    assert len(pages) == 1
    assert pages[0].text == "one two three four five six seven eight nine"


class TestFailureClassifier:
    """Verify deterministic rule-based failure analysis buckets."""

    def test_unanswerable_refused_and_false_answer(self) -> None:
        q = EvalQuestion(id="q1", question="Budget?", answerable=False, difficulty="unanswerable", status="approved")
        ok, bucket, *_ = classify_retrieval_failure(q, [], truncated_chunks=0)
        assert ok is True
        assert bucket == "NONE"

        hit = [SearchResult(chunk=_chunk("a.pdf", "unrelated"), score=0.4)]
        ok2, bucket2, *_ = classify_retrieval_failure(q, hit, truncated_chunks=0)
        assert ok2 is False
        assert bucket2 == "FALSE_ANSWER_ON_UNANSWERABLE"

    def test_answerable_below_threshold_wrong_doc_wrong_page_and_missing_evidence(self) -> None:
        q = EvalQuestion(
            id="q2",
            question="Threshold?",
            answerable=True,
            difficulty="medium",
            expected_filename="target.pdf",
            expected_pages=[3],
            must_contain_any=["46 degrees"],
            status="approved",
        )
        assert classify_retrieval_failure(q, [], 0)[1] == "BELOW_THRESHOLD"

        wrong_doc = [SearchResult(chunk=_chunk("other.pdf", "text", 3, 3), score=0.6)]
        assert classify_retrieval_failure(q, wrong_doc, 0)[1] == "WRONG_DOCUMENT"

        wrong_page = [SearchResult(chunk=_chunk("target.pdf", "46 degrees", 1, 1), score=0.6)]
        ok_wp, bucket_wp, diag_wp, page_hit, _ = classify_retrieval_failure(q, wrong_page, truncated_chunks=2)
        assert ok_wp is False
        assert bucket_wp == "RIGHT_DOC_WRONG_PAGE"
        assert page_hit is False
        assert "256-token" in diag_wp

        missing_ev = [SearchResult(chunk=_chunk("target.pdf", "different content", 3, 3), score=0.6)]
        assert classify_retrieval_failure(q, missing_ev, 0)[1] == "MISSING_EVIDENCE"

        good = [SearchResult(chunk=_chunk("target.pdf", "exceeds 46 degrees C", 3, 3), score=0.7)]
        ok_g, bucket_g, _, page_hit_g, ev_hit_g = classify_retrieval_failure(q, good, 0)
        assert ok_g is True
        assert bucket_g == "NONE"
        assert page_hit_g is True
        assert ev_hit_g is True


def test_eval_api_full_stage2_comparison_and_export(tmp_path: Path) -> None:
    db_path = tmp_path / "eval_test.db"
    settings = Settings(database_path=db_path)
    store = SQLiteVectorStore(db_path)
    eval_store = EvalStore(db_path)
    app = create_app(
        settings=settings,
        embedder=DeterministicHashEmbedder(dimension=64),
        llm_provider=FakeLLM("unused"),
        store=store,
        eval_store=eval_store,
    )
    client = TestClient(app)

    # Seed two real documents via the normal upload API
    r1 = client.post(
        "/api/documents/upload",
        files={"file": ("grid.txt", b"Error ERR-GRID-412 means phase imbalance on Feeder B.", "text/plain")},
    )
    r2 = client.post(
        "/api/documents/upload",
        files={"file": ("aurora.txt", b"ROV-Kestrel operates down to 2800 meters depth.", "text/plain")},
    )
    assert r1.status_code == 201 and r2.status_code == 201
    initial_counts = store.counts()

    # Draft question excluded until approved
    q_draft = client.post(
        "/api/eval/questions",
        json={
            "question": "What does ERR-GRID-412 mean?",
            "answerable": True,
            "expected_filename": "grid.txt",
            "expected_pages": [1],
            "must_contain_any": ["ERR-GRID-412"],
            "status": "draft",
        },
    )
    assert q_draft.status_code == 201
    draft_id = q_draft.json()["id"]

    # Running with 0 approved questions returns 400
    assert (
        client.post(
            "/api/eval/runs/retrieval",
            json={"configs": [{"name": "bm25_test", "retrieval_mode": "bm25"}]},
        ).status_code
        == 400
    )

    # Approve question + add unanswerable question
    patched = client.patch(f"/api/eval/questions/{draft_id}", json={"status": "approved"})
    assert patched.status_code == 200 and patched.json()["status"] == "approved"
    client.post(
        "/api/eval/questions",
        json={
            "question": "What is the price of a Mars ticket?",
            "answerable": False,
            "difficulty": "unanswerable",
            "status": "approved",
        },
    )

    # Compare BM25 vs Dense in isolation
    run_resp = client.post(
        "/api/eval/runs/retrieval",
        json={
            "configs": [
                {"name": "bm25_w160", "chunk_size_words": 160, "overlap_words": 32, "top_k": 2, "similarity_threshold": 0.0, "retrieval_mode": "bm25"},
                {"name": "dense_strict", "chunk_size_words": 160, "overlap_words": 32, "top_k": 2, "similarity_threshold": 0.9, "retrieval_mode": "dense"},
            ]
        },
    )
    assert run_resp.status_code == 201
    runs = run_resp.json()
    assert len(runs) == 2

    # BM25 finds exact ERR-GRID-412 & refuses unanswerable question
    bm25_run = runs[0]
    assert bm25_run["mrr"] == pytest.approx(1.0)
    assert bm25_run["page_hit_rate"] == pytest.approx(1.0)
    assert bm25_run["refusal_recall"] == pytest.approx(1.0)
    assert bm25_run["refusal_precision"] == pytest.approx(1.0)

    # Strict dense over-refuses answerable question (FP=1, TP=1 => precision=0.5, recall=1.0)
    dense_run = runs[1]
    assert dense_run["refusal_precision"] == pytest.approx(0.5)
    assert dense_run["refusal_recall"] == pytest.approx(1.0)

    # Live Workspace SQLite counts were NOT mutated
    assert store.counts() == initial_counts

    # Export CSV & JSON + delete cascade
    csv_resp = client.get(f"/api/eval/runs/{bm25_run['id']}/export?format=csv")
    assert csv_resp.status_code == 200
    assert "failure_bucket" in csv_resp.text
    assert client.get(f"/api/eval/runs/{bm25_run['id']}/export?format=json").status_code == 200
    assert client.delete(f"/api/eval/runs/{bm25_run['id']}").status_code == 200
    assert client.get(f"/api/eval/runs/{bm25_run['id']}").status_code == 404

    store.close()
    eval_store.close()


def test_eval_store_crud_and_cascade(tmp_path: Path) -> None:
    store = EvalStore(tmp_path / "crud.db")
    q = store.create_question(
        EvalQuestionCreate(question="How does RRF work?", status="draft", expected_pages=[2, 2, 1])
    )
    assert q.expected_pages == [1, 2]
    updated = store.update_question(q.id, EvalQuestionUpdate(status="approved"))
    assert updated is not None and updated.status == "approved"
    assert store.delete_question(q.id) is True
    assert store.get_question(q.id) is None
    store.close()


def test_stage1_generate_drafts_and_stage3_end_to_end(tmp_path: Path) -> None:
    db_path = tmp_path / "stage13.db"
    settings = Settings(database_path=db_path)
    store = SQLiteVectorStore(db_path)
    eval_store = EvalStore(db_path)

    class ScriptedLLM(FakeLLM):
        def generate(self, system_prompt: str, user_prompt: str) -> str:
            self.calls += 1
            if "valid JSON object" in system_prompt:
                return (
                    '```json\n'
                    '{"question": "What depth is ROV-Kestrel rated for?", '
                    '"expected_answer": "2800 meters", '
                    '"evidence_phrase": "2800 meters"}\n'
                    '```'
                )
            return "ROV-Kestrel is rated to 2800 meters [C1]."

    app = create_app(
        settings=settings,
        embedder=DeterministicHashEmbedder(dimension=64),
        llm_provider=ScriptedLLM(""),
        store=store,
        eval_store=eval_store,
    )
    client = TestClient(app)

    client.post(
        "/api/documents/upload",
        files={"file": ("aurora.txt", b"ROV-Kestrel operates down to 2800 meters depth.", "text/plain")},
    )

    # Stage 1: generates strictly draft questions grounded in exact SQLite metadata
    gen = client.post("/api/eval/questions/generate", json={"max_chunks": 1})
    assert gen.status_code == 201
    drafts = gen.json()
    assert len(drafts) == 1
    assert drafts[0]["status"] == "draft"
    assert drafts[0]["expected_filename"] == "aurora.txt"
    assert drafts[0]["expected_pages"] == [1]

    # Approve it & run Stage 3 end-to-end eval
    qid = drafts[0]["id"]
    assert client.patch(f"/api/eval/questions/{qid}", json={"status": "approved"}).status_code == 200
    e2e = client.post(
        "/api/eval/runs/end-to-end",
        json={
            "config": {
                "name": "e2e_bm25",
                "chunk_size_words": 160,
                "overlap_words": 32,
                "top_k": 2,
                "similarity_threshold": 0.0,
                "retrieval_mode": "bm25",
            }
        },
    )
    assert e2e.status_code == 201
    body = e2e.json()
    assert body["stage"] == "end_to_end"
    assert body["citation_validity_rate"] == pytest.approx(1.0)
    assert body["answer_keyword_score_avg"] == pytest.approx(1.0)
    assert body["results"][0]["generated_answer"] is not None
    assert body["results"][0]["passed"] is True

    store.close()
    eval_store.close()


def test_stage3_flags_invalid_citation_bucket(tmp_path: Path) -> None:
    db_path = tmp_path / "invalid_cite.db"
    settings = Settings(database_path=db_path)
    store = SQLiteVectorStore(db_path)
    eval_store = EvalStore(db_path)
    app = create_app(
        settings=settings,
        embedder=DeterministicHashEmbedder(dimension=64),
        llm_provider=FakeLLM("The value is 42 [C9]."),
        store=store,
        eval_store=eval_store,
    )
    client = TestClient(app)

    client.post(
        "/api/documents/upload",
        files={"file": ("doc.txt", b"The calibrated value is 42 units.", "text/plain")},
    )
    client.post(
        "/api/eval/questions",
        json={
            "question": "What is the calibrated value?",
            "answerable": True,
            "expected_filename": "doc.txt",
            "expected_pages": [1],
            "must_contain_any": ["42"],
            "status": "approved",
        },
    )
    e2e = client.post(
        "/api/eval/runs/end-to-end",
        json={
            "config": {
                "name": "bad_cite",
                "chunk_size_words": 160,
                "overlap_words": 32,
                "top_k": 2,
                "similarity_threshold": 0.0,
                "retrieval_mode": "bm25",
            }
        },
    )
    assert e2e.status_code == 201
    res = e2e.json()["results"][0]
    assert res["passed"] is False
    assert res["failure_bucket"] == "INVALID_CITATION"
    assert res["invalid_citations"] == ["C9"]

    store.close()
    eval_store.close()


def test_stage2_preserves_cross_page_provenance_for_matching_config(tmp_path: Path) -> None:
    db_path = tmp_path / "crosspage.db"
    settings = Settings(database_path=db_path)
    store = SQLiteVectorStore(db_path)
    eval_store = EvalStore(db_path)
    app = create_app(
        settings=settings,
        embedder=DeterministicHashEmbedder(dimension=64),
        llm_provider=FakeLLM("unused"),
        store=store,
        eval_store=eval_store,
    )
    client = TestClient(app)

    pymupdf = pytest.importorskip("pymupdf")
    pdf = pymupdf.open()
    p1 = pdf.new_page()
    p1.insert_text((72, 72), "Page one introduces Alpha system.")
    p2 = pdf.new_page()
    p2.insert_text((72, 72), "Page two specifies ERR-CROSS-999 limit.")
    pdf_bytes = pdf.tobytes()
    pdf.close()

    assert client.post(
        "/api/documents/upload",
        files={"file": ("cross.pdf", pdf_bytes, "application/pdf")},
    ).status_code == 201

    client.post(
        "/api/eval/questions",
        json={
            "question": "Where is ERR-CROSS-999 documented?",
            "answerable": True,
            "expected_filename": "cross.pdf",
            "expected_pages": [2],
            "must_contain_any": ["ERR-CROSS-999"],
            "status": "approved",
        },
    )
    run = client.post(
        "/api/eval/runs/retrieval",
        json={
            "configs": [
                {
                    "name": "bm25_default_match",
                    "chunk_size_words": 160,
                    "overlap_words": 32,
                    "top_k": 2,
                    "similarity_threshold": 0.0,
                    "retrieval_mode": "bm25",
                }
            ]
        },
    )
    assert run.status_code == 201
    detail = run.json()[0]
    assert detail["page_hit_rate"] == pytest.approx(1.0)
    assert detail["results"][0]["passed"] is True

    store.close()
    eval_store.close()
