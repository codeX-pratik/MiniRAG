"""Stage 1 assisted draft question generator grounded directly in real chunks.

Every generated question is saved with ``status="draft"`` and exact chunk/page
metadata from SQLite so users must explicitly review and approve items before
they enter any evaluation run.
"""

from __future__ import annotations

import json
import re

from backend.core.llm_provider import LLMProvider
from backend.core.storage import SQLiteVectorStore
from backend.logging_config import get_logger
from backend.models import Chunk, EvalQuestionCreate

logger = get_logger(__name__)

CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

GEN_SYSTEM_PROMPT = """You write concise factual evaluation questions strictly from the provided passage.
Return ONLY a valid JSON object matching this exact schema (no markdown commentary):
{
  "question": "A specific question answerable strictly from this passage",
  "expected_answer": "Short factual answer directly from the passage",
  "evidence_phrase": "Exact short phrase copied verbatim from the passage"
}"""


def _extract_json_object(raw_text: str) -> dict | None:
    """Parse a JSON object from raw LLM output, stripping optional code fences."""
    text = raw_text.strip()
    fence_match = CODE_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def _select_sample_chunks(
    store: SQLiteVectorStore,
    document_ids: list[str] | None,
    max_chunks: int,
    workspace_id: str = "default",
) -> list[Chunk]:
    """Select diverse real chunks across requested documents (round-robin)."""
    docs = store.list_documents(workspace_id=workspace_id)
    if document_ids is not None:
        allowed = set(document_ids)
        docs = [d for d in docs if d.id in allowed]
    if not docs:
        return []

    per_doc_chunks: list[list[Chunk]] = []
    for doc in docs:
        chunks = store.get_document_chunks(doc.id, limit=50, offset=0)
        if chunks:
            per_doc_chunks.append(chunks)

    selected: list[Chunk] = []
    idx = 0
    while len(selected) < max_chunks and per_doc_chunks:
        progressed = False
        for bucket in per_doc_chunks:
            if idx < len(bucket) and len(selected) < max_chunks:
                selected.append(bucket[idx])
                progressed = True
        if not progressed:
            break
        idx += 1

    return selected


def generate_draft_questions(
    store: SQLiteVectorStore,
    llm_provider: LLMProvider,
    document_ids: list[str] | None = None,
    max_chunks: int = 3,
    workspace_id: str = "default",
) -> list[EvalQuestionCreate]:
    """Draft human-reviewable evaluation questions directly from stored chunks.

    Ground-truth filename, page range, and source chunk ID come strictly from
    SQLite metadata—never guessed by the LLM.
    """
    chunks = _select_sample_chunks(
        store,
        document_ids=document_ids,
        max_chunks=max_chunks,
        workspace_id=workspace_id,
    )
    if not chunks:
        raise ValueError("No indexed document chunks available to generate questions from.")

    drafts: list[EvalQuestionCreate] = []
    for chunk in chunks:
        user_prompt = (
            f"DOCUMENT: {chunk.filename} (pages {chunk.page_start}-{chunk.page_end})\n"
            f"PASSAGE:\n{chunk.text}\n\n"
            "Generate one specific factual question strictly answerable from this passage."
        )
        raw_reply = llm_provider.generate(
            system_prompt=GEN_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )
        parsed = _extract_json_object(raw_reply)
        if not parsed:
            logger.warning("Skipping unparseable draft question output for chunk=%s", chunk.id)
            continue

        question_text = str(parsed.get("question", "")).strip()
        expected_answer = str(parsed.get("expected_answer", "")).strip() or None
        evidence_phrase = str(parsed.get("evidence_phrase", "")).strip()
        if len(question_text) < 5:
            continue

        pages = list(range(chunk.page_start, chunk.page_end + 1))
        drafts.append(
            EvalQuestionCreate(
                question=question_text,
                answerable=True,
                difficulty="medium",
                document_id=chunk.document_id,
                expected_filename=chunk.filename,
                expected_pages=pages,
                must_contain_any=[evidence_phrase] if evidence_phrase else [],
                expected_answer=expected_answer,
                source_chunk_id=chunk.id,
                status="draft",
            )
        )

    if not drafts:
        raise ValueError("LLM did not produce any valid JSON draft questions.")

    return drafts
