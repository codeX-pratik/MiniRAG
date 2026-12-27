"""CLI tool to inspect retrieved chunks and similarity scores without calling an LLM."""

from __future__ import annotations

import argparse
from pathlib import Path

from backend.config import load_settings
from backend.core.embeddings import create_embedding_provider
from backend.core.retriever import Retriever
from backend.core.storage import SQLiteVectorStore
from backend.logging_config import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect MiniRAG Top-K retrieval results.")
    parser.add_argument("query", type=str, help="Question or search query")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.30,
        help="Minimum cosine similarity threshold (dense/hybrid)",
    )
    parser.add_argument(
        "--mode",
        choices=["dense", "bm25", "hybrid"],
        default="dense",
        help="Retrieval mode to inspect",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Optional SQLite database path override",
    )
    args = parser.parse_args()

    settings = load_settings()
    configure_logging(settings.log_level)

    store = SQLiteVectorStore(args.db or settings.database_path)
    try:
        embedder = create_embedding_provider(settings)
        retriever = Retriever(store=store, embedder=embedder)
        output = retriever.retrieve(
            query=args.query,
            top_k=args.top_k,
            similarity_threshold=args.threshold,
            retrieval_mode=args.mode,
        )

        print(
            f"\nQuery: {args.query}\n"
            f"Mode: {args.mode} | Hits: {len(output.results)} | "
            f"Embed: {output.embedding_ms:.2f} ms | Retrieve: {output.retrieval_ms:.2f} ms\n"
        )
        if not output.results:
            print("No chunks matched above the threshold.")
            return

        for idx, item in enumerate(output.results, start=1):
            c = item.chunk
            pages = f"p. {c.page_start}" if c.page_start == c.page_end else f"p. {c.page_start}-{c.page_end}"
            snippet = " ".join(c.text.split())[:220]
            print(f"[{idx}] score={item.score:.4f} | {c.filename} ({pages}) | {c.word_count} words")
            print(f"    {snippet}...\n")
    finally:
        store.close()


if __name__ == "__main__":
    main()
