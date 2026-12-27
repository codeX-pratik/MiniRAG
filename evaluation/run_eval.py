"""Reproducible evaluation runner comparing chunking & retrieval experiments.

Saves actual, unfabricated metrics + full config snapshots to JSON and CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as a script
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.config import load_settings
from backend.core.chunker import chunk_pages
from backend.core.document_processor import process_document_path
from backend.core.embeddings import (
    DeterministicHashEmbedder,
    EmbeddingProvider,
    create_embedding_provider,
)
from backend.core.retriever import Retriever
from backend.core.storage import SQLiteVectorStore
from backend.core.text_cleaner import clean_pages
from backend.models import DocumentRecord, RetrievalMode
from evaluation.metrics import (
    mean_reciprocal_rank,
    percentile,
    precision_at_k,
    recall_at_k,
)


@dataclass(frozen=True)
class ExperimentConfig:
    """Single experiment configuration."""

    name: str
    chunk_size_words: int
    overlap_words: int
    top_k: int
    threshold: float
    retrieval_mode: RetrievalMode


DEFAULT_EXPERIMENTS: list[ExperimentConfig] = [
    ExperimentConfig("dense_w160_o32", 160, 32, 3, 0.25, "dense"),
    ExperimentConfig("bm25_w160_o32", 160, 32, 3, 0.0, "bm25"),
    ExperimentConfig("hybrid_w160_o32", 160, 32, 3, 0.25, "hybrid"),
    ExperimentConfig("dense_w500_o100", 500, 100, 3, 0.25, "dense"),
    ExperimentConfig("hybrid_w80_o16", 80, 16, 3, 0.25, "hybrid"),
]


def _ingest_eval_docs(
    store: SQLiteVectorStore,
    embedder: EmbeddingProvider,
    docs_dir: Path,
    doc_filenames: list[str],
    chunk_size_words: int,
    overlap_words: int,
) -> int:
    total_chunks = 0
    for filename in doc_filenames:
        extracted = process_document_path(docs_dir / filename)
        cleaned = clean_pages(extracted.pages)
        doc_id = str(uuid.uuid4())
        chunks = chunk_pages(
            document_id=doc_id,
            filename=extracted.filename,
            pages=cleaned,
            chunk_size_words=chunk_size_words,
            overlap_words=overlap_words,
        )
        vectors = embedder.embed_texts([c.text for c in chunks])
        record = DocumentRecord(
            id=doc_id,
            filename=extracted.filename,
            file_type=extracted.file_type,
            file_size_bytes=extracted.file_size_bytes,
            sha256=extracted.sha256,
            page_count=extracted.page_count,
            chunk_count=len(chunks),
            status="ready",
            embedding_model=embedder.model_name,
        )
        store.insert_document_with_chunks(record, chunks, vectors, embedder.model_name)
        total_chunks += len(chunks)
    return total_chunks


def run_experiment(
    config: ExperimentConfig,
    dataset: dict[str, Any],
    docs_dir: Path,
    embedder: EmbeddingProvider,
) -> dict[str, Any]:
    """Execute one retrieval experiment against an isolated in-memory SQLite store."""
    store = SQLiteVectorStore(Path(":memory:"))
    try:
        total_chunks = _ingest_eval_docs(
            store=store,
            embedder=embedder,
            docs_dir=docs_dir,
            doc_filenames=dataset["documents"],
            chunk_size_words=config.chunk_size_words,
            overlap_words=config.overlap_words,
        )
        retriever = Retriever(store=store, embedder=embedder)

        p_scores: list[float] = []
        r_scores: list[float] = []
        mrr_runs: list[tuple[list[str], set[str]]] = []
        refusal_correct = 0
        refusal_total = 0
        retrieval_latencies_ms: list[float] = []
        embedding_latencies_ms: list[float] = []
        per_question: list[dict[str, Any]] = []

        for item in dataset["questions"]:
            output = retriever.retrieve(
                query=item["question"],
                top_k=config.top_k,
                similarity_threshold=config.threshold,
                retrieval_mode=config.retrieval_mode,
            )
            retrieval_latencies_ms.append(output.retrieval_ms)
            embedding_latencies_ms.append(output.embedding_ms)
            retrieved_docs = [r.chunk.filename for r in output.results]
            retrieved_texts_joined = " ".join(r.chunk.text for r in output.results).lower()

            if item["answerable"]:
                relevant = set(item["relevant_docs"])
                # Deduplicate doc names while preserving rank order for doc-level MRR/Recall
                dedup_docs = list(dict.fromkeys(retrieved_docs))
                p_k = precision_at_k(retrieved_docs, relevant, config.top_k)
                r_k = recall_at_k(dedup_docs, relevant, config.top_k)
                mrr_runs.append((dedup_docs, relevant))
                p_scores.append(p_k)
                r_scores.append(r_k)
                evidence_hit = any(
                    phrase.lower() in retrieved_texts_joined
                    for phrase in item.get("must_contain_any", [])
                )
                per_question.append(
                    {
                        "id": item["id"],
                        "answerable": True,
                        "retrieved_docs": retrieved_docs,
                        "top_score": output.results[0].score if output.results else None,
                        "precision_at_k": round(p_k, 4),
                        "recall_at_k": round(r_k, 4),
                        "evidence_hit": evidence_hit,
                        "retrieval_ms": output.retrieval_ms,
                    }
                )
            else:
                refusal_total += 1
                correctly_refused = len(output.results) == 0
                if correctly_refused:
                    refusal_correct += 1
                per_question.append(
                    {
                        "id": item["id"],
                        "answerable": False,
                        "retrieved_docs": retrieved_docs,
                        "top_score": output.results[0].score if output.results else None,
                        "correctly_refused": correctly_refused,
                        "retrieval_ms": output.retrieval_ms,
                    }
                )

        evidence_hits = [q["evidence_hit"] for q in per_question if q["answerable"]]
        return {
            "experiment": config.name,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "embedding_model": embedder.model_name,
            "embedding_dim": embedder.dimension,
            "retrieval_mode": config.retrieval_mode,
            "chunk_size_words": config.chunk_size_words,
            "overlap_words": config.overlap_words,
            "top_k": config.top_k,
            "threshold": config.threshold,
            "total_chunks": total_chunks,
            "precision_at_k": round(sum(p_scores) / len(p_scores), 4) if p_scores else 0.0,
            "recall_at_k": round(sum(r_scores) / len(r_scores), 4) if r_scores else 0.0,
            "mrr": round(mean_reciprocal_rank(mrr_runs), 4),
            "evidence_hit_rate": (
                round(sum(1 for h in evidence_hits if h) / len(evidence_hits), 4)
                if evidence_hits
                else 0.0
            ),
            "refusal_accuracy": (
                round(refusal_correct / refusal_total, 4) if refusal_total > 0 else 0.0
            ),
            "retrieval_latency_p50_ms": round(percentile(retrieval_latencies_ms, 50), 3),
            "retrieval_latency_p95_ms": round(percentile(retrieval_latencies_ms, 95), 3),
            "embedding_latency_p50_ms": round(percentile(embedding_latencies_ms, 50), 3),
            "per_question": per_question,
        }
    finally:
        store.close()


def save_results(results: list[dict[str, Any]], output_dir: Path) -> tuple[Path, Path]:
    """Save experiment outputs to timestamped JSON and CSV files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    json_path = output_dir / f"eval_{stamp}.json"
    csv_path = output_dir / f"eval_{stamp}.csv"

    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    csv_fields = [
        "experiment",
        "embedding_model",
        "retrieval_mode",
        "chunk_size_words",
        "overlap_words",
        "top_k",
        "threshold",
        "total_chunks",
        "precision_at_k",
        "recall_at_k",
        "mrr",
        "evidence_hit_rate",
        "refusal_accuracy",
        "retrieval_latency_p50_ms",
        "retrieval_latency_p95_ms",
        "embedding_latency_p50_ms",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in results:
            writer.writerow({field: row[field] for field in csv_fields})

    return json_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MiniRAG retrieval evaluation experiments.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=REPO_ROOT / "evaluation" / "dataset.json",
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=REPO_ROOT / "evaluation" / "sample_docs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "evaluation" / "results",
    )
    parser.add_argument(
        "--use-hash-embedder",
        action="store_true",
        help="Use offline DeterministicHashEmbedder (non-semantic baseline check).",
    )
    args = parser.parse_args()

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.use_hash_embedder:
        embedder: EmbeddingProvider = DeterministicHashEmbedder(dimension=384)
    else:
        settings = load_settings()
        embedder = create_embedding_provider(settings)

    results = [
        run_experiment(cfg, dataset=dataset, docs_dir=args.docs_dir, embedder=embedder)
        for cfg in DEFAULT_EXPERIMENTS
    ]
    json_path, csv_path = save_results(results, args.output_dir)

    print(f"\nEmbedder: {embedder.model_name} ({embedder.dimension}d)")
    print(f"{'Experiment':<20} {'Chunks':>6} {'P@3':>6} {'R@3':>6} {'MRR':>6} {'EvHit':>6} {'Refuse':>7} {'RetP50':>8} {'RetP95':>8}")
    print("-" * 82)
    for r in results:
        print(
            f"{r['experiment']:<20} {r['total_chunks']:>6} "
            f"{r['precision_at_k']:>6.3f} {r['recall_at_k']:>6.3f} {r['mrr']:>6.3f} "
            f"{r['evidence_hit_rate']:>6.3f} {r['refusal_accuracy']:>7.3f} "
            f"{r['retrieval_latency_p50_ms']:>7.2f}ms {r['retrieval_latency_p95_ms']:>7.2f}ms"
        )
    print(f"\nSaved JSON: {json_path}\nSaved CSV : {csv_path}")


if __name__ == "__main__":
    main()
