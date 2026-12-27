"""Isolated Stage 2 retrieval evaluation runner with rule-based failure analysis.

Runs every requested configuration inside an ephemeral in-memory SQLite vector
store so the user's live Workspace index is never mutated.
"""

from __future__ import annotations

import csv
import io
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from backend.config import Settings
from backend.core.chunker import (
    DEFAULT_MAX_MODEL_TOKENS,
    build_chunking_config_key,
    chunk_pages,
)
from backend.core.citations import build_snippet
from backend.core.embeddings import EmbeddingProvider
from backend.core.llm_provider import LLMProvider
from backend.core.retriever import Retriever
from backend.core.service import MiniRAGService
from backend.core.storage import SQLiteVectorStore
from backend.models import (
    ChatRequest,
    Chunk,
    DocumentRecord,
    EvalConfigSpec,
    EvalQuestion,
    EvalQuestionResult,
    EvalRetrievedSource,
    EvalRunDetail,
    ExtractedPage,
    FailureBucket,
    SearchResult,
)
from evaluation.metrics import (
    citation_accuracy,
    keyword_answer_relevance,
    mean_reciprocal_rank,
    percentile,
    precision_at_k,
    recall_at_k,
)


def _dedupe_overlap_join(prev_text: str, next_text: str, max_overlap_words: int = 160) -> str:
    """Join adjacent chunk texts while stripping duplicated overlapping words."""
    prev_words = prev_text.split()
    next_words = next_text.split()
    limit = min(len(prev_words), len(next_words), max_overlap_words)
    overlap = 0
    for k in range(limit, 0, -1):
        if prev_words[-k:] == next_words[:k]:
            overlap = k
            break
    if overlap == 0:
        return f"{prev_text} {next_text}".strip()
    return " ".join(prev_words + next_words[overlap:]).strip()


def reconstruct_pages_from_chunks(chunks: list[Chunk]) -> list[ExtractedPage]:
    """Reconstruct ordered per-page text from stored chunks without duplicating overlap.

    Allows re-chunking experiments (e.g., 80w vs 160w vs 500w) without persisting
    raw uploaded PDF bytes on disk.
    """
    if not chunks:
        return []

    ordered = sorted(chunks, key=lambda c: c.chunk_index)
    # Assign each chunk to its starting page and merge sequential chunks cleanly
    merged_text = ordered[0].text
    page_texts: dict[int, str] = {}
    current_page = ordered[0].page_start
    page_texts[current_page] = ordered[0].text

    for prev_chunk, chunk in zip(ordered, ordered[1:]):
        if chunk.page_start == prev_chunk.page_start:
            page_texts[chunk.page_start] = _dedupe_overlap_join(
                page_texts[chunk.page_start], chunk.text
            )
        else:
            # Strip overlap inherited from the previous chunk so words aren't doubled
            prev_words = merged_text.split()
            cur_words = chunk.text.split()
            limit = min(len(prev_words), len(cur_words), 160)
            overlap = 0
            for k in range(limit, 0, -1):
                if prev_words[-k:] == cur_words[:k]:
                    overlap = k
                    break
            remainder = " ".join(cur_words[overlap:]).strip()
            if remainder:
                existing = page_texts.get(chunk.page_start, "")
                page_texts[chunk.page_start] = (
                    f"{existing} {remainder}".strip() if existing else remainder
                )
        merged_text = _dedupe_overlap_join(merged_text, chunk.text)

    return [
        ExtractedPage(page_number=page_num, text=text)
        for page_num, text in sorted(page_texts.items())
        if text.strip()
    ]


def _page_range_matches(expected_pages: list[int], page_start: int, page_end: int) -> bool:
    if not expected_pages:
        return True
    return any(page_start <= p <= page_end for p in expected_pages)


def classify_retrieval_failure(
    question: EvalQuestion,
    results: list[SearchResult],
    truncated_chunks: int,
) -> tuple[bool, FailureBucket, str, bool | None, bool | None]:
    """Deterministically classify a retrieval outcome without calling an LLM.

    Returns ``(passed, bucket, diagnostic, page_hit, evidence_hit)``.
    """
    if not question.answerable:
        if not results:
            return (
                True,
                "NONE",
                "Correctly refused unanswerable question (no chunks passed threshold).",
                None,
                None,
            )
        top = results[0]
        return (
            False,
            "FALSE_ANSWER_ON_UNANSWERABLE",
            (
                f"Retrieved {len(results)} chunk(s) for an unanswerable question "
                f"(top: {top.chunk.filename} p.{top.chunk.page_start}, score {top.score:.3f}). "
                "Raise similarity threshold or check lexical keyword overlap in BM25/Hybrid."
            ),
            None,
            None,
        )

    if not results:
        return (
            False,
            "BELOW_THRESHOLD",
            (
                "Zero chunks passed the similarity threshold. "
                "Try lowering similarity_threshold, switching to Hybrid mode, or rephrasing."
            ),
            False if question.expected_pages else None,
            False if question.must_contain_any else None,
        )

    expected_doc = question.expected_filename
    doc_matched = [r for r in results if not expected_doc or r.chunk.filename == expected_doc]
    if expected_doc and not doc_matched:
        got_docs = ", ".join(sorted({r.chunk.filename for r in results}))
        return (
            False,
            "WRONG_DOCUMENT",
            (
                f"Expected '{expected_doc}' but retrieved: {got_docs}. "
                "Try Hybrid/BM25 for exact identifiers or adjust chunk size."
            ),
            False if question.expected_pages else None,
            False if question.must_contain_any else None,
        )

    page_hit: bool | None = None
    if question.expected_pages:
        page_hit = any(
            _page_range_matches(question.expected_pages, r.chunk.page_start, r.chunk.page_end)
            for r in doc_matched
        )
        if not page_hit:
            got_pages = ", ".join(
                sorted(
                    {
                        f"p.{r.chunk.page_start}"
                        if r.chunk.page_start == r.chunk.page_end
                        else f"p.{r.chunk.page_start}-{r.chunk.page_end}"
                        for r in doc_matched
                    }
                )
            )
            trunc_note = (
                f" Note: {truncated_chunks} chunk(s) exceeded the 256-token embedding limit."
                if truncated_chunks > 0
                else ""
            )
            return (
                False,
                "RIGHT_DOC_WRONG_PAGE",
                (
                    f"Found '{expected_doc}' at {got_pages}, missing expected page(s) "
                    f"{question.expected_pages}. Inspect chunk boundaries or try smaller chunks."
                    f"{trunc_note}"
                ),
                False,
                False if question.must_contain_any else None,
            )

    evidence_hit: bool | None = None
    if question.must_contain_any:
        joined = " ".join(r.chunk.text for r in doc_matched).lower()
        evidence_hit = any(phrase.lower() in joined for phrase in question.must_contain_any)
        if not evidence_hit:
            return (
                False,
                "MISSING_EVIDENCE",
                (
                    "Retrieved expected document/page, but none of the expected evidence phrases "
                    "appeared in the returned chunks. Try higher Top-K or smaller overlap."
                ),
                page_hit,
                False,
            )

    return (
        True,
        "NONE",
        "Retrieved expected source passage within Top-K.",
        page_hit,
        evidence_hit,
    )


def _populate_isolated_store(
    source_store: SQLiteVectorStore,
    embedder: EmbeddingProvider,
    docs: list[DocumentRecord],
    config: EvalConfigSpec,
) -> tuple[SQLiteVectorStore, int, int]:
    """Populate an isolated in-memory vector store for one evaluation config.

    When a document's stored chunks already match ``config.chunk_size_words``
    and ``config.overlap_words``, reuse those exact Chunk objects verbatim so
    cross-page provenance (``page_start``..``page_end``) is preserved with zero
    reconstruction loss.
    """
    temp_store = SQLiteVectorStore(Path(":memory:"))
    target_key = build_chunking_config_key(config.chunk_size_words, config.overlap_words)
    total_chunks = 0
    truncated_chunks = 0

    for doc in docs:
        existing_chunks = source_store.get_document_chunks(doc.id, limit=5000, offset=0)
        if not existing_chunks:
            continue

        new_doc_id = str(uuid.uuid4())
        reused_vectors: np.ndarray | None = None
        if all(c.chunking_config == target_key for c in existing_chunks):
            snap_chunks, snap_matrix = source_store.load_search_snapshot(document_ids=[doc.id])
            if (
                len(snap_chunks) == len(existing_chunks)
                and snap_matrix.ndim == 2
                and snap_matrix.shape[0] == len(existing_chunks)
            ):
                re_chunks = [c.model_copy(update={"document_id": new_doc_id}) for c in snap_chunks]
                reused_vectors = snap_matrix
            else:
                re_chunks = [c.model_copy(update={"document_id": new_doc_id}) for c in existing_chunks]
        else:
            pages = reconstruct_pages_from_chunks(existing_chunks)
            if not pages:
                continue
            re_chunks = chunk_pages(
                document_id=new_doc_id,
                filename=doc.filename,
                pages=pages,
                chunk_size_words=config.chunk_size_words,
                overlap_words=config.overlap_words,
            )

        truncated_chunks += sum(
            1 for c in re_chunks if c.token_estimate > DEFAULT_MAX_MODEL_TOKENS
        )
        if reused_vectors is not None:
            vectors = reused_vectors
        elif config.retrieval_mode == "bm25":
            # BM25 does not use dense vectors; avoid unnecessary embedding API calls.
            vectors = np.zeros((len(re_chunks), embedder.dimension), dtype=np.float32)
        else:
            vectors = embedder.embed_texts([c.text for c in re_chunks])
        record = DocumentRecord(
            id=new_doc_id,
            filename=doc.filename,
            file_type=doc.file_type,
            file_size_bytes=doc.file_size_bytes,
            sha256=doc.sha256,
            page_count=doc.page_count,
            chunk_count=len(re_chunks),
            status="ready",
            embedding_model=embedder.model_name,
        )
        temp_store.insert_document_with_chunks(record, re_chunks, vectors, embedder.model_name)
        total_chunks += len(re_chunks)

    return temp_store, total_chunks, truncated_chunks


def run_retrieval_evaluation(
    store: SQLiteVectorStore,
    embedder: EmbeddingProvider,
    questions: list[EvalQuestion],
    config: EvalConfigSpec,
    document_ids: list[str] | None = None,
    workspace_id: str = "default",
) -> EvalRunDetail:
    """Evaluate a single RAG configuration in an isolated in-memory vector store."""
    if config.overlap_words >= config.chunk_size_words:
        raise ValueError(
            f"Config '{config.name}': overlap_words ({config.overlap_words}) must be "
            f"less than chunk_size_words ({config.chunk_size_words})."
        )
    if not questions:
        raise ValueError("At least one approved evaluation question is required.")

    docs = store.list_documents(workspace_id=workspace_id)
    if document_ids is not None:
        allowed = set(document_ids)
        docs = [d for d in docs if d.id in allowed]
    if not docs:
        raise ValueError("No indexed documents match the selected document filter.")

    temp_store, total_chunks, truncated_chunks = _populate_isolated_store(
        source_store=store,
        embedder=embedder,
        docs=docs,
        config=config,
    )

    try:

        retriever = Retriever(store=temp_store, embedder=embedder)

        p_scores: list[float] = []
        r_scores: list[float] = []
        mrr_runs: list[tuple[list[str], set[str]]] = []
        page_hits: list[bool] = []
        evidence_hits: list[bool] = []
        retrieval_latencies: list[float] = []
        embedding_latencies: list[float] = []
        per_question: list[EvalQuestionResult] = []

        # Confusion counts for refusal (positive class = unanswerable / should refuse)
        tp_refuse = 0
        fn_false_answer = 0
        fp_over_refuse = 0
        tn_answered = 0

        for q in questions:
            out = retriever.retrieve(
                query=q.question,
                top_k=config.top_k,
                similarity_threshold=config.similarity_threshold,
                retrieval_mode=config.retrieval_mode,
            )
            retrieval_latencies.append(out.retrieval_ms)
            embedding_latencies.append(out.embedding_ms)

            passed, bucket, diagnostic, page_hit, evidence_hit = classify_retrieval_failure(
                question=q,
                results=out.results,
                truncated_chunks=truncated_chunks,
            )

            sources = [
                EvalRetrievedSource(
                    rank=idx,
                    chunk_id=r.chunk.id,
                    filename=r.chunk.filename,
                    page_start=r.chunk.page_start,
                    page_end=r.chunk.page_end,
                    score=r.score,
                    snippet=build_snippet(r.chunk.text, max_chars=200),
                )
                for idx, r in enumerate(out.results, start=1)
            ]

            if q.answerable:
                if not out.results:
                    fp_over_refuse += 1
                else:
                    tn_answered += 1

                retrieved_docs = [r.chunk.filename for r in out.results]
                dedup_docs = list(dict.fromkeys(retrieved_docs))
                relevant_set = {q.expected_filename} if q.expected_filename else set()
                p_k = precision_at_k(retrieved_docs, relevant_set, config.top_k) if relevant_set else None
                r_k = recall_at_k(dedup_docs, relevant_set, config.top_k) if relevant_set else None
                rr = (
                    (1.0 / (dedup_docs.index(q.expected_filename) + 1))
                    if q.expected_filename and q.expected_filename in dedup_docs
                    else (0.0 if relevant_set else None)
                )
                if p_k is not None:
                    p_scores.append(p_k)
                if r_k is not None:
                    r_scores.append(r_k)
                if relevant_set:
                    mrr_runs.append((dedup_docs, relevant_set))
                if page_hit is not None:
                    page_hits.append(page_hit)
                if evidence_hit is not None:
                    evidence_hits.append(evidence_hit)

                per_question.append(
                    EvalQuestionResult(
                        question_id=q.id,
                        question=q.question,
                        answerable=True,
                        difficulty=q.difficulty,
                        passed=passed,
                        failure_bucket=bucket,
                        diagnostic=diagnostic,
                        expected_filename=q.expected_filename,
                        expected_pages=q.expected_pages,
                        retrieved_sources=sources,
                        top_score=out.results[0].score if out.results else None,
                        precision_at_k=round(p_k, 4) if p_k is not None else None,
                        recall_at_k=round(r_k, 4) if r_k is not None else None,
                        reciprocal_rank=round(rr, 4) if rr is not None else None,
                        page_hit=page_hit,
                        evidence_hit=evidence_hit,
                        retrieval_ms=out.retrieval_ms,
                        embedding_ms=out.embedding_ms,
                    )
                )
            else:
                if not out.results:
                    tp_refuse += 1
                    correctly_refused = True
                else:
                    fn_false_answer += 1
                    correctly_refused = False

                per_question.append(
                    EvalQuestionResult(
                        question_id=q.id,
                        question=q.question,
                        answerable=False,
                        difficulty=q.difficulty,
                        passed=passed,
                        failure_bucket=bucket,
                        diagnostic=diagnostic,
                        retrieved_sources=sources,
                        top_score=out.results[0].score if out.results else None,
                        correctly_refused=correctly_refused,
                        retrieval_ms=out.retrieval_ms,
                        embedding_ms=out.embedding_ms,
                    )
                )

        unanswerable_total = tp_refuse + fn_false_answer
        answerable_total = fp_over_refuse + tn_answered
        refusal_accuracy = (tp_refuse / unanswerable_total) if unanswerable_total > 0 else 0.0
        refusal_precision = (
            tp_refuse / (tp_refuse + fp_over_refuse)
            if (tp_refuse + fp_over_refuse) > 0
            else 0.0
        )
        refusal_recall = (
            tp_refuse / (tp_refuse + fn_false_answer)
            if (tp_refuse + fn_false_answer) > 0
            else 0.0
        )

        return EvalRunDetail(
            id=str(uuid.uuid4()),
            name=config.name,
            stage="retrieval",
            created_at=datetime.now(timezone.utc),
            embedding_model=embedder.model_name,
            embedding_dim=embedder.dimension,
            config=config,
            total_chunks=total_chunks,
            truncated_chunks=truncated_chunks,
            question_count=len(questions),
            answerable_count=answerable_total,
            unanswerable_count=unanswerable_total,
            precision_at_k=round(sum(p_scores) / len(p_scores), 4) if p_scores else 0.0,
            recall_at_k=round(sum(r_scores) / len(r_scores), 4) if r_scores else 0.0,
            mrr=round(mean_reciprocal_rank(mrr_runs), 4) if mrr_runs else 0.0,
            page_hit_rate=(
                round(sum(1 for h in page_hits if h) / len(page_hits), 4)
                if page_hits
                else None
            ),
            evidence_hit_rate=(
                round(sum(1 for h in evidence_hits if h) / len(evidence_hits), 4)
                if evidence_hits
                else None
            ),
            refusal_accuracy=round(refusal_accuracy, 4),
            refusal_precision=round(refusal_precision, 4),
            refusal_recall=round(refusal_recall, 4),
            retrieval_p50_ms=round(percentile(retrieval_latencies, 50), 3),
            retrieval_p95_ms=round(percentile(retrieval_latencies, 95), 3),
            embedding_p50_ms=round(percentile(embedding_latencies, 50), 3),
            results=per_question,
        )
    finally:
        temp_store.close()


def run_to_csv(detail: EvalRunDetail) -> str:
    """Serialize per-question evaluation outcomes and diagnostics to CSV."""
    output = io.StringIO()
    fields = [
        "run_name",
        "retrieval_mode",
        "chunk_size_words",
        "overlap_words",
        "question_id",
        "question",
        "answerable",
        "difficulty",
        "passed",
        "failure_bucket",
        "expected_filename",
        "expected_pages",
        "top_score",
        "precision_at_k",
        "recall_at_k",
        "reciprocal_rank",
        "page_hit",
        "evidence_hit",
        "correctly_refused",
        "citation_valid",
        "answer_keyword_score",
        "generation_ms",
        "retrieval_ms",
        "embedding_ms",
        "diagnostic",
    ]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for item in detail.results:
        writer.writerow(
            {
                "run_name": detail.name,
                "retrieval_mode": detail.config.retrieval_mode,
                "chunk_size_words": detail.config.chunk_size_words,
                "overlap_words": detail.config.overlap_words,
                "question_id": item.question_id,
                "question": item.question,
                "answerable": item.answerable,
                "difficulty": item.difficulty,
                "passed": item.passed,
                "failure_bucket": item.failure_bucket,
                "expected_filename": item.expected_filename or "",
                "expected_pages": ",".join(str(p) for p in item.expected_pages),
                "top_score": item.top_score if item.top_score is not None else "",
                "precision_at_k": item.precision_at_k if item.precision_at_k is not None else "",
                "recall_at_k": item.recall_at_k if item.recall_at_k is not None else "",
                "reciprocal_rank": item.reciprocal_rank if item.reciprocal_rank is not None else "",
                "page_hit": item.page_hit if item.page_hit is not None else "",
                "evidence_hit": item.evidence_hit if item.evidence_hit is not None else "",
                "correctly_refused": item.correctly_refused if item.correctly_refused is not None else "",
                "citation_valid": item.citation_valid if item.citation_valid is not None else "",
                "answer_keyword_score": (
                    item.answer_keyword_score if item.answer_keyword_score is not None else ""
                ),
                "generation_ms": item.generation_ms if item.generation_ms is not None else "",
                "retrieval_ms": item.retrieval_ms,
                "embedding_ms": item.embedding_ms,
                "diagnostic": item.diagnostic,
            }
        )
    return output.getvalue()


def run_end_to_end_evaluation(
    settings: Settings,
    store: SQLiteVectorStore,
    embedder: EmbeddingProvider,
    llm_provider: LLMProvider,
    questions: list[EvalQuestion],
    config: EvalConfigSpec,
    document_ids: list[str] | None = None,
    workspace_id: str = "default",
) -> EvalRunDetail:
    """Run Stage 3 end-to-end QA eval on ONE config in an isolated in-memory store.

    Measures citation validity, refusal precision/recall, lexical fact coverage,
    and separated embedding / retrieval / generation latencies.
    """
    if config.overlap_words >= config.chunk_size_words:
        raise ValueError(
            f"Config '{config.name}': overlap_words ({config.overlap_words}) must be "
            f"less than chunk_size_words ({config.chunk_size_words})."
        )
    if not questions:
        raise ValueError("At least one approved evaluation question is required.")

    docs = store.list_documents(workspace_id=workspace_id)
    if document_ids is not None:
        allowed = set(document_ids)
        docs = [d for d in docs if d.id in allowed]
    if not docs:
        raise ValueError("No indexed documents match the selected document filter.")

    temp_store, total_chunks, truncated_chunks = _populate_isolated_store(
        source_store=store,
        embedder=embedder,
        docs=docs,
        config=config,
    )

    try:
        isolated_service = MiniRAGService(
            settings=settings,
            store=temp_store,
            embedder=embedder,
            llm_provider=llm_provider,
        )

        p_scores: list[float] = []
        r_scores: list[float] = []
        mrr_runs: list[tuple[list[str], set[str]]] = []
        page_hits: list[bool] = []
        evidence_hits: list[bool] = []
        cite_checks: list[float] = []
        kw_scores: list[float] = []
        ret_lat: list[float] = []
        emb_lat: list[float] = []
        gen_lat: list[float] = []
        per_question: list[EvalQuestionResult] = []

        tp_refuse = 0
        fn_false_answer = 0
        fp_over_refuse = 0
        tn_answered = 0

        for q in questions:
            chat_res = isolated_service.answer_question(
                ChatRequest(
                    query=q.question,
                    top_k=config.top_k,
                    similarity_threshold=config.similarity_threshold,
                    retrieval_mode=config.retrieval_mode,
                )
            )
            ret_lat.append(chat_res.latency_ms.retrieval_ms)
            emb_lat.append(chat_res.latency_ms.embedding_ms)
            gen_lat.append(chat_res.latency_ms.generation_ms)

            sources = [
                EvalRetrievedSource(
                    rank=idx,
                    chunk_id=r.chunk.id,
                    filename=r.chunk.filename,
                    page_start=r.chunk.page_start,
                    page_end=r.chunk.page_end,
                    score=r.score,
                    snippet=build_snippet(r.chunk.text, max_chars=200),
                )
                for idx, r in enumerate(chat_res.retrieved_chunks, start=1)
            ]

            passed, bucket, diagnostic, page_hit, evidence_hit = classify_retrieval_failure(
                question=q,
                results=chat_res.retrieved_chunks,
                truncated_chunks=truncated_chunks,
            )

            cite_valid_flag: bool | None = None
            kw_score: float | None = None
            correctly_refused: bool | None = None

            if not q.answerable:
                if chat_res.refused:
                    tp_refuse += 1
                    correctly_refused = True
                    passed = True
                    bucket = "NONE"
                    diagnostic = f"Correctly refused ({chat_res.refusal_reason})."
                else:
                    fn_false_answer += 1
                    correctly_refused = False
                    passed = False
                    bucket = "FALSE_ANSWER_ON_UNANSWERABLE"
                    diagnostic = "LLM answered an unanswerable question instead of refusing."
            else:
                if chat_res.refused:
                    fp_over_refuse += 1
                    passed = False
                    if chat_res.retrieved_chunks:
                        bucket = "RETRIEVED_BUT_REFUSED"
                        diagnostic = (
                            "Passages were retrieved, but the LLM refused to answer. "
                            "Check chunk relevance or prompt grounding strictness."
                        )
                    else:
                        bucket = "BELOW_THRESHOLD"
                else:
                    tn_answered += 1
                    if chat_res.invalid_citations:
                        cite_valid_flag = False
                        passed = False
                        bucket = "INVALID_CITATION"
                        diagnostic = (
                            f"LLM emitted unverified citation tag(s): {chat_res.invalid_citations}."
                        )
                    else:
                        expected_page = q.expected_pages[0] if q.expected_pages else None
                        cite_score = citation_accuracy(
                            [(c.filename, c.page_start, c.page_end) for c in chat_res.citations],
                            q.expected_filename,
                            expected_page,
                            chat_res.invalid_citations,
                        )
                        cite_valid_flag = cite_score >= 1.0
                        cite_checks.append(cite_score)

                    if q.must_contain_any:
                        kw_score = round(
                            keyword_answer_relevance(chat_res.answer, q.must_contain_any), 4
                        )
                        kw_scores.append(kw_score)

                retrieved_docs = [r.chunk.filename for r in chat_res.retrieved_chunks]
                dedup_docs = list(dict.fromkeys(retrieved_docs))
                relevant_set = {q.expected_filename} if q.expected_filename else set()
                if relevant_set:
                    p_scores.append(precision_at_k(retrieved_docs, relevant_set, config.top_k))
                    r_scores.append(recall_at_k(dedup_docs, relevant_set, config.top_k))
                    mrr_runs.append((dedup_docs, relevant_set))
                if page_hit is not None:
                    page_hits.append(page_hit)
                if evidence_hit is not None:
                    evidence_hits.append(evidence_hit)

            per_question.append(
                EvalQuestionResult(
                    question_id=q.id,
                    question=q.question,
                    answerable=q.answerable,
                    difficulty=q.difficulty,
                    passed=passed,
                    failure_bucket=bucket,
                    diagnostic=diagnostic,
                    expected_filename=q.expected_filename,
                    expected_pages=q.expected_pages,
                    retrieved_sources=sources,
                    top_score=chat_res.retrieved_chunks[0].score if chat_res.retrieved_chunks else None,
                    page_hit=page_hit,
                    evidence_hit=evidence_hit,
                    correctly_refused=correctly_refused,
                    generated_answer=chat_res.answer,
                    citation_valid=cite_valid_flag,
                    invalid_citations=chat_res.invalid_citations,
                    answer_keyword_score=kw_score,
                    generation_ms=chat_res.latency_ms.generation_ms,
                    retrieval_ms=chat_res.latency_ms.retrieval_ms,
                    embedding_ms=chat_res.latency_ms.embedding_ms,
                )
            )

        unanswerable_total = tp_refuse + fn_false_answer
        answerable_total = fp_over_refuse + tn_answered

        return EvalRunDetail(
            id=str(uuid.uuid4()),
            name=config.name,
            stage="end_to_end",
            created_at=datetime.now(timezone.utc),
            embedding_model=embedder.model_name,
            embedding_dim=embedder.dimension,
            config=config,
            total_chunks=total_chunks,
            truncated_chunks=truncated_chunks,
            question_count=len(questions),
            answerable_count=answerable_total,
            unanswerable_count=unanswerable_total,
            precision_at_k=round(sum(p_scores) / len(p_scores), 4) if p_scores else 0.0,
            recall_at_k=round(sum(r_scores) / len(r_scores), 4) if r_scores else 0.0,
            mrr=round(mean_reciprocal_rank(mrr_runs), 4) if mrr_runs else 0.0,
            page_hit_rate=(
                round(sum(1 for h in page_hits if h) / len(page_hits), 4) if page_hits else None
            ),
            evidence_hit_rate=(
                round(sum(1 for h in evidence_hits if h) / len(evidence_hits), 4)
                if evidence_hits
                else None
            ),
            refusal_accuracy=(
                round(tp_refuse / unanswerable_total, 4) if unanswerable_total > 0 else 0.0
            ),
            refusal_precision=(
                round(tp_refuse / (tp_refuse + fp_over_refuse), 4)
                if (tp_refuse + fp_over_refuse) > 0
                else 0.0
            ),
            refusal_recall=(
                round(tp_refuse / (tp_refuse + fn_false_answer), 4)
                if (tp_refuse + fn_false_answer) > 0
                else 0.0
            ),
            retrieval_p50_ms=round(percentile(ret_lat, 50), 3),
            retrieval_p95_ms=round(percentile(ret_lat, 95), 3),
            embedding_p50_ms=round(percentile(emb_lat, 50), 3),
            citation_validity_rate=(
                round(sum(cite_checks) / len(cite_checks), 4) if cite_checks else None
            ),
            answer_keyword_score_avg=(
                round(sum(kw_scores) / len(kw_scores), 4) if kw_scores else None
            ),
            generation_p50_ms=round(percentile(gen_lat, 50), 3),
            results=per_question,
        )
    finally:
        temp_store.close()
