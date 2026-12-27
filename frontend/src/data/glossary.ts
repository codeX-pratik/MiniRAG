export interface GlossaryEntry {
  term: string;
  short: string;
  detail: string;
  example?: string;
}

export const GLOSSARY: Record<string, GlossaryEntry> = {
  embeddings: {
    term: "Embeddings",
    short:
      "Lists of numbers that represent the meaning of text so similar ideas land close together.",
    detail:
      "MiniRAG passes each chunk and question through Gemini embeddings (gemini-embedding-001) to produce 768 numbers (or 384 with optional local MiniLM). Sentences about the same concept produce similar patterns of numbers even when they use different words.",
    example: '"Battery overheating" and "cell temperature exceeds 46°C" sit close together.',
  },
  chunks: {
    term: "Chunks",
    short:
      "Smaller overlapping passages sliced from a document so MiniRAG searches focused text instead of whole files.",
    detail:
      "By default, MiniRAG creates 160-word chunks with 32 words of overlap between neighbors so facts near a boundary are not cut in half. Every chunk fits safely inside MiniLM’s 256-token limit.",
  },
  cosine_similarity: {
    term: "Cosine similarity",
    short:
      "A score (-1 to 1) measuring how closely two text vectors point in the same direction. Not a probability of correctness.",
    detail:
      "MiniRAG computes cosine similarity manually in NumPy as the dot product of L2-normalized vectors. Higher usually means closer topic match; calibrate thresholds empirically per corpus and embedding model.",
  },
  top_k: {
    term: "Top-K",
    short: "Controls how many highest-ranked passages are retrieved for your question.",
    detail:
      "Setting Top-K = 5 retrieves up to 5 passages that clear the threshold. Larger K gives the LLM more context but may add noise and slow down CPU generation.",
  },
  similarity_threshold: {
    term: "Similarity threshold",
    short:
      "Minimum relevance score required before passing chunks to the LLM. Higher values trigger more refusals.",
    detail:
      "If no chunk reaches this threshold (dense or hybrid mode), MiniRAG short-circuits and refuses without calling the configured LLM—saving time and reducing guesswork.",
  },
  dense: {
    term: "Dense retrieval",
    short: "Finds passages with similar meaning using embedding vectors and cosine similarity.",
    detail:
      "Great for paraphrased questions where exact words do not match, though it can occasionally miss rare acronyms or exact error codes.",
  },
  bm25: {
    term: "BM25",
    short: "Classic keyword search that rewards rare, exact matching words inside a passage.",
    detail:
      "MiniRAG implements Okapi BM25 (k1=1.5, b=0.75) in pure Python. Ideal for error codes like ERR-GRID-412, model names, and part numbers.",
  },
  hybrid: {
    term: "Hybrid (RRF)",
    short:
      "Combines dense meaning search and BM25 keyword search using Reciprocal Rank Fusion.",
    detail:
      "RRF merges the two rankings by position (1 / (60 + rank)) rather than raw score, because cosine and BM25 scores use completely different scales.",
  },
  rrf: {
    term: "RRF (Reciprocal Rank Fusion)",
    short:
      "A simple formula that merges multiple ranked lists so passages ranked well by both rise to the top.",
    detail:
      "Each ranking contributes 1 / (k + rank) where k=60. It avoids needing to normalize incompatible cosine (0–1) and BM25 (unbounded) scores.",
  },
  precision_at_k: {
    term: "Precision@K",
    short: "Out of the top K passages returned, what fraction actually came from relevant documents.",
    detail:
      "High Precision@K means less clutter in the retrieved set. If 2 of 3 returned chunks are relevant, Precision@3 = 0.667.",
  },
  recall_at_k: {
    term: "Recall@K",
    short: "Out of all relevant documents that exist, what fraction were found inside the top K.",
    detail:
      "High Recall@K means important sources were not missed. Recall can be 1.0 even if extra unrelated chunks also appeared.",
  },
  mrr: {
    term: "MRR (Mean Reciprocal Rank)",
    short: "How near the top the first relevant result appeared (1.0 = rank #1 on average).",
    detail:
      "Scores 1/1 = 1.0 for rank #1, 1/2 = 0.5 for rank #2, 1/3 = 0.33 for rank #3, and 0 if missed.",
  },
  refusal_accuracy: {
    term: "Refusal accuracy",
    short:
      "How reliably the system declines questions that cannot be answered from the uploaded documents.",
    detail:
      "In MiniRAG’s preliminary 12-question run there are only 3 unanswerable questions, so 0.333 means 1/3 refused and 0.667 means 2/3 refused.",
  },
  p95_latency: {
    term: "P95 latency",
    short: "The time below which 95% of measured requests completed.",
    detail:
      "In MiniRAG’s benchmark table, Ret P95 measures cached NumPy retrieval only—excluding query embedding (~7.9 ms P50) and local CPU LLM generation (~10–33 s).",
  },
  citation_validation: {
    term: "Citation validation",
    short:
      "Checks that every [C#] tag matches an actually retrieved passage. Does not prove factual truth.",
    detail:
      "If the model invents a tag like [C9] that was never retrieved, MiniRAG flags it in invalid_citations rather than fabricating a page number.",
  },
};

export interface HelpTopic {
  id: string;
  title: string;
  summary: string;
  points: string[];
}

export const HELP_TOPICS: HelpTopic[] = [
  {
    id: "getting-started",
    title: "Getting started",
    summary: "Four quick steps to run your first grounded query.",
    points: [
      "Open the Workspace and upload a text-searchable PDF or TXT file (up to 20 MB).",
      "Wait for the document status badge to show 'ready'—its text is cleaned, chunked, and embedded.",
      "Ask a specific question about facts inside that document.",
      "Click inline [C1] / [C2] citations or open the Retrieval Inspector to verify source pages.",
    ],
  },
  {
    id: "understanding-rag",
    title: "Understanding RAG",
    summary: "Retrieval-Augmented Generation grounds LLM answers in your own files.",
    points: [
      "Instead of relying only on memory, MiniRAG searches your uploaded documents first.",
      "Only the top matching passages (chunks) are passed into the language model prompt.",
      "If nothing matches above the similarity threshold, MiniRAG refuses without calling the LLM.",
    ],
  },
  {
    id: "uploading-documents",
    title: "Uploading documents",
    summary: "What MiniRAG accepts and how files are validated.",
    points: [
      "Supported formats: .pdf (with an embedded text layer) and .txt (UTF-8 or Latin-1).",
      "Maximum upload size is 20 MB, enforced while streaming the file.",
      "Duplicate files (identical SHA-256 hash) are rejected with a 409 error so nothing is indexed twice.",
      "Scanned image-only PDFs are rejected clearly because OCR is not included in v1.",
    ],
  },
  {
    id: "asking-questions",
    title: "Asking questions",
    summary: "How to get focused, well-cited answers.",
    points: [
      "Ask one clear question at a time rather than combining unrelated requests.",
      "Check specific document boxes in the sidebar to restrict search to those files.",
      "Use Dense mode for paraphrased meaning, BM25 for exact codes/IDs, or Hybrid to combine both.",
      "Remember: scores from Dense (0–1), BM25 (unbounded), and Hybrid RRF (~0.01–0.03) are not on the same scale.",
    ],
  },
  {
    id: "understanding-retrieval",
    title: "Understanding retrieval",
    summary: "How to read the Retrieval Inspector cards.",
    points: [
      "Each card shows a tag ([C1]), retrieval mode, score, filename, page range (e.g., p. 1–2), and chunk text.",
      "A similarity score measures closeness in embedding space—it is NOT a probability that the answer is correct.",
      "Cross-page ranges like p. 1–2 mean the chunk started on page 1 and continued onto page 2.",
    ],
  },
  {
    id: "understanding-citations",
    title: "Understanding citations",
    summary: "What [C1] tags verify—and what they do not.",
    points: [
      "[C1] maps to the first retrieved passage shown in the Retrieval Inspector.",
      "Click any validated citation to highlight its chunk or jump straight to it in the source viewer.",
      "Any tag not present in the retrieved set is flagged separately under invalid_citations.",
      "Important: validation proves source-reference integrity, NOT that the claim is logically entailed.",
    ],
  },
  {
    id: "understanding-benchmarks",
    title: "Understanding benchmarks",
    summary: "How to interpret MiniRAG's preliminary experiment table.",
    points: [
      "All displayed results come verbatim from evaluation/results/eval_20261226_205144.csv.",
      "The dataset has 12 questions (9 answerable, 3 unanswerable)—treat results as preliminary.",
      "Higher P@3 means fewer unrelated chunks; higher R@3 means fewer missed docs; higher MRR means relevant hits ranked closer to #1.",
      "Ret P95 excludes query embedding (~7.9 ms P50) and CPU LLM generation (~10–33 s).",
    ],
  },
  {
    id: "eval-lab",
    title: "Using the Evaluation Lab",
    summary: "Three-stage workflow to measure and debug your RAG pipeline.",
    points: [
      "1. Questions: Add verified questions (with expected doc, page, and key phrase) plus unanswerables—or draft 3 with AI for human review (always saved as 'draft' first).",
      "2. Run Tests: Compare presets (Hybrid, Dense, BM25, 80w/160w/500w) inside an isolated in-memory index in ~1–2s—never mutating your live Workspace.",
      "3. Results: Inspect rule-based failure buckets (BELOW_THRESHOLD, WRONG_DOCUMENT, RIGHT_DOC_WRONG_PAGE, MISSING_EVIDENCE, FALSE_ANSWER_ON_UNANSWERABLE, INVALID_CITATION) and export CSV or JSON.",
      "Optional Stage 3 runs the full LLM on one chosen config to check citation validity, refusal precision/recall, and answer coverage.",
    ],
  },
  {
    id: "troubleshooting",
    title: "Troubleshooting",
    summary: "Quick fixes for common messages.",
    points: [
      "Backend offline: run `python -m uvicorn backend.main:app --reload --port 8000` from the MiniRAG root folder.",
      "LLM unavailable: verify `GROQ_API_KEY` (and `GEMINI_API_KEY` for embeddings) are set correctly in `.env` and restart the backend.",
      "Duplicate upload (409): identical content is already indexed—delete it first if you want to re-upload.",
      "Too many refusals: try rephrasing with document terms or gently lowering the similarity threshold.",
    ],
  },
];
