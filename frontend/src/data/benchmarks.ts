export interface BenchmarkRow {
  experiment: string;
  embeddingModel: string;
  retrievalMode: "dense" | "bm25" | "hybrid";
  chunkSizeWords: number;
  overlapWords: number;
  topK: number;
  threshold: number;
  totalChunks: number;
  precisionAtK: number;
  recallAtK: number;
  mrr: number;
  evidenceHitRate: number;
  refusalAccuracy: number;
  refusedCount: number;
  unanswerableTotal: number;
  retrievalP50Ms: number;
  retrievalP95Ms: number;
  embeddingP50Ms: number;
  note: string;
  isTruncationCase?: boolean;
}

/**
 * Verbatim measured results from evaluation/results/eval_20261226_205144.csv
 * Corpus: 2 sample docs, 12 questions (9 answerable, 3 unanswerable).
 * Embedding model: all-MiniLM-L6-v2 (384 dimensions), CPU.
 */
export const BENCHMARK_DATA: BenchmarkRow[] = [
  {
    experiment: "dense_w160_o32",
    embeddingModel: "all-MiniLM-L6-v2",
    retrievalMode: "dense",
    chunkSizeWords: 160,
    overlapWords: 32,
    topK: 3,
    threshold: 0.25,
    totalChunks: 5,
    precisionAtK: 0.5556,
    recallAtK: 1.0,
    mrr: 1.0,
    evidenceHitRate: 1.0,
    refusalAccuracy: 0.6667,
    refusedCount: 2,
    unanswerableTotal: 3,
    retrievalP50Ms: 0.133,
    retrievalP95Ms: 0.304,
    embeddingP50Ms: 7.89,
    note: "Best refusal gate (2/3) & fastest retrieval",
  },
  {
    experiment: "bm25_w160_o32",
    embeddingModel: "all-MiniLM-L6-v2",
    retrievalMode: "bm25",
    chunkSizeWords: 160,
    overlapWords: 32,
    topK: 3,
    threshold: 0.0,
    totalChunks: 5,
    precisionAtK: 0.5926,
    recallAtK: 1.0,
    mrr: 1.0,
    evidenceHitRate: 1.0,
    refusalAccuracy: 0.3333,
    refusedCount: 1,
    unanswerableTotal: 3,
    retrievalP50Ms: 0.294,
    retrievalP95Ms: 0.753,
    embeddingP50Ms: 0.0,
    note: "Lexical exact-match; no embedding step",
  },
  {
    experiment: "hybrid_w160_o32",
    embeddingModel: "all-MiniLM-L6-v2",
    retrievalMode: "hybrid",
    chunkSizeWords: 160,
    overlapWords: 32,
    topK: 3,
    threshold: 0.25,
    totalChunks: 5,
    precisionAtK: 0.6296,
    recallAtK: 1.0,
    mrr: 1.0,
    evidenceHitRate: 1.0,
    refusalAccuracy: 0.3333,
    refusedCount: 1,
    unanswerableTotal: 3,
    retrievalP50Ms: 0.609,
    retrievalP95Ms: 0.928,
    embeddingP50Ms: 9.296,
    note: "Default chunking + RRF fusion lift",
  },
  {
    experiment: "dense_w500_o100",
    embeddingModel: "all-MiniLM-L6-v2",
    retrievalMode: "dense",
    chunkSizeWords: 500,
    overlapWords: 100,
    topK: 3,
    threshold: 0.25,
    totalChunks: 2,
    precisionAtK: 0.2222,
    recallAtK: 0.6667,
    mrr: 0.6667,
    evidenceHitRate: 0.6667,
    refusalAccuracy: 0.6667,
    refusedCount: 2,
    unanswerableTotal: 3,
    retrievalP50Ms: 0.172,
    retrievalP95Ms: 0.324,
    embeddingP50Ms: 11.131,
    note: "Degraded by silent >256-token truncation",
    isTruncationCase: true,
  },
  {
    experiment: "hybrid_w80_o16",
    embeddingModel: "all-MiniLM-L6-v2",
    retrievalMode: "hybrid",
    chunkSizeWords: 80,
    overlapWords: 16,
    topK: 3,
    threshold: 0.25,
    totalChunks: 10,
    precisionAtK: 0.8148,
    recallAtK: 1.0,
    mrr: 1.0,
    evidenceHitRate: 1.0,
    refusalAccuracy: 0.3333,
    refusedCount: 1,
    unanswerableTotal: 3,
    retrievalP50Ms: 0.664,
    retrievalP95Ms: 0.945,
    embeddingP50Ms: 8.046,
    note: "Highest P@3 on small corpus",
  },
];

export interface ArchitectureStage {
  num: string;
  id: string;
  title: string;
  module: string;
  description: string;
  detail: string;
}

export const ARCHITECTURE_STAGES: ArchitectureStage[] = [
  {
    num: "01",
    id: "extract",
    title: "Extract & Validate",
    module: "backend/core/document_processor.py",
    description:
      "Stream-enforced 20 MB upload cap, %PDF- magic-byte signature verification, SHA-256 deduplication, and explicit OCR-required errors for scanned image-only PDFs.",
    detail: "Preserves 1-based page numbers via PyMuPDF before any text normalization.",
  },
  {
    num: "02",
    id: "chunk",
    title: "Clean & Chunk",
    module: "backend/core/text_cleaner.py + chunker.py",
    description:
      "Repairs hyphenated line breaks and strips repeated PDF headers/footers before slicing overlapping word windows aligned to MiniLM’s 256-token limit.",
    detail: "Tracks page_start, page_end, character offsets, and SHA-256 chunk hashes.",
  },
  {
    num: "03",
    id: "embed",
    title: "Embed Vectors",
    module: "backend/core/embeddings.py",
    description:
      "Batches chunks through Gemini embeddings (gemini-embedding-001) to emit 768-dimensional L2-normalized float32 vectors, guarding explicitly against zero-norm or NaN values.",
    detail: "Supports optional local MiniLM (384-d) for offline benchmarks; blocks mixing models.",
  },
  {
    num: "04",
    id: "retrieve",
    title: "Retrieve Manually",
    module: "similarity.py + bm25.py + storage.py",
    description:
      "Stores vectors atomically as SQLite float32 BLOBs with WAL + cascade delete, cached in memory for vectorized NumPy cosine search alongside pure-Python Okapi BM25 and RRF.",
    detail: "Supports document-ID filtering, Top-K ranking, and dense / BM25 / hybrid modes.",
  },
  {
    num: "05",
    id: "ground",
    title: "Ground & Refuse",
    module: "prompt_builder.py + llm_provider.py",
    description:
      "Formats retrieved chunks as [C1], [C2] tags and short-circuits below the similarity threshold—refusing out-of-domain queries with zero LLM compute.",
    detail: "Uses Groq REST API (qwen/qwen3.8-27b) with bounded retries and fail-fast auth errors.",
  },
  {
    num: "06",
    id: "cite",
    title: "Validate Citations",
    module: "backend/core/citations.py",
    description:
      "Extracts inline [C#] tags after generation and verifies each strictly against the retrieved chunk set, surfacing fabricated tags separately in invalid_citations.",
    detail: "Verifies source-reference integrity—distinct from proof of factual entailment.",
  },
];

export const TECH_STACK = [
  {
    layer: "Backend & API",
    items: "Python 3.14 · FastAPI · Pydantic · Uvicorn",
    why: "Typed request/response contracts with streamed upload checks and clear HTTP error codes.",
  },
  {
    layer: "Document & Chunking",
    items: "PyMuPDF · Custom Word Chunker",
    why: "1-based page metadata, scanned-PDF detection, and cross-page SHA-256 deduplication.",
  },
  {
    layer: "Embeddings & Math",
    items: "Gemini Embeddings (768-d) · NumPy",
    why: "Zero PyTorch in production (Render Free 512 MB safe), manual L2 normalization, and vectorized cosine similarity—no FAISS or ChromaDB hiding math.",
  },
  {
    layer: "Lexical & Storage",
    items: "Pure-Python BM25 · RRF · SQLite WAL",
    why: "Atomic float32 BLOB persistence with cascade delete and sub-millisecond matrix cache.",
  },
  {
    layer: "LLM Provider",
    items: "Groq REST API (qwen/qwen3.8-27b)",
    why: "Fast hosted inference (~0.25–0.4s/answer) with backend-only API keys, bounded retries, and fail-fast auth errors.",
  },
  {
    layer: "Frontend & Testing",
    items: "React 19 · TypeScript · Tailwind v4 · pytest",
    why: "79 offline unit/API/security/concurrency tests with deterministic doubles; zero heavy UI framework bloat.",
  },
];

export const LIMITATIONS = [
  {
    title: "Citation validation is not factual entailment",
    detail:
      "MiniRAG verifies that a cited [C#] tag belongs to an actually retrieved chunk and page. It does not prove every claim inside the sentence is fully entailed by that chunk.",
  },
  {
    title: "Similarity scores are not correctness probabilities",
    detail:
      "A cosine score of 0.55 means semantic proximity in embedding space—not a 55% probability that the answer is right. Thresholds must be calibrated per corpus.",
  },
  {
    title: "Preliminary 12-question evaluation sample",
    detail:
      "With only 3 unanswerable questions, a 0.333 refusal score means 1/3 refused and 0.667 means 2/3 refused. Expanding to 30–50 questions with refusal precision/recall is the next eval step.",
  },
  {
    title: "No OCR for scanned image-only PDFs in v1",
    detail:
      "Image-only PDFs are explicitly detected and rejected with an OCR-required error instead of silently indexing empty text.",
  },
  {
    title: "Single-turn QA only",
    detail:
      "Each question is retrieved independently. Multi-turn conversational follow-ups with coreference query rewriting are intentionally deferred post-v1.",
  },
  {
    title: "Retrieval latency excludes LLM inference",
    detail:
      "The 0.304 ms P95 metric measures NumPy search over cached vectors only—excluding query embedding (~7.9 ms P50) and LLM inference (~0.25–2 s on hosted APIs or ~10–33 s cold start on CPU Ollama).",
  },
];
