export type RetrievalMode = "dense" | "bm25" | "hybrid";

export interface DocumentRecord {
  id: string;
  filename: string;
  file_type: "pdf" | "txt";
  file_size_bytes: number;
  sha256: string;
  page_count: number;
  chunk_count: number;
  status: "pending" | "processing" | "ready" | "failed";
  error_message: string | null;
  embedding_model: string | null;
  created_at: string;
}

export interface Chunk {
  id: string;
  document_id: string;
  filename: string;
  chunk_index: number;
  text: string;
  word_count: number;
  token_estimate: number;
  page_start: number;
  page_end: number;
  char_start: number;
  char_end: number;
  chunk_hash: string;
  chunking_config: string;
}

export interface SearchResult {
  chunk: Chunk;
  score: number;
  retrieval_mode: RetrievalMode;
  citation_label: string | null;
}

export interface Citation {
  label: string;
  chunk_id: string;
  document_id: string;
  filename: string;
  page_start: number;
  page_end: number;
  snippet: string;
  score: number;
}

export interface LatencyBreakdown {
  embedding_ms: number;
  retrieval_ms: number;
  generation_ms: number;
  total_ms: number;
}

export interface ChatRequest {
  query: string;
  top_k: number;
  similarity_threshold: number;
  document_ids: string[] | null;
  retrieval_mode: RetrievalMode;
}

export interface ChatResponse {
  answer: string;
  refused: boolean;
  refusal_reason: string | null;
  citations: Citation[];
  invalid_citations: string[];
  retrieved_chunks: SearchResult[];
  latency_ms: LatencyBreakdown;
  citation_note: string;
}

export interface HealthResponse {
  status: string;
  app_env: string;
  embedding_model: string;
  embedding_dim: number;
  llm_provider: string;
  llm_model: string;
  llm_reachable: boolean;
  llm_status: string;
  document_count: number;
  chunk_count: number;
  max_documents_per_workspace?: number;
  max_upload_mb?: number;
  require_workspace_token?: boolean;
}

export interface ChatEntry {
  id: string;
  question: string;
  response: ChatResponse;
}

/* -------------------------------------------------------------------------- */
/* Evaluation Lab Types                                                       */
/* -------------------------------------------------------------------------- */

export type EvalQuestionStatus = "draft" | "approved";
export type EvalDifficulty = "easy" | "medium" | "hard" | "unanswerable";
export type FailureBucket =
  | "NONE"
  | "BELOW_THRESHOLD"
  | "WRONG_DOCUMENT"
  | "RIGHT_DOC_WRONG_PAGE"
  | "MISSING_EVIDENCE"
  | "FALSE_ANSWER_ON_UNANSWERABLE"
  | "RETRIEVED_BUT_REFUSED"
  | "INVALID_CITATION";

export interface EvalQuestion {
  id: string;
  question: string;
  answerable: boolean;
  difficulty: EvalDifficulty;
  document_id: string | null;
  expected_filename: string | null;
  expected_pages: number[];
  must_contain_any: string[];
  expected_answer: string | null;
  source_chunk_id: string | null;
  status: EvalQuestionStatus;
  created_at: string;
  updated_at: string;
}

export interface EvalQuestionCreate {
  question: string;
  answerable: boolean;
  difficulty: EvalDifficulty;
  document_id?: string | null;
  expected_filename?: string | null;
  expected_pages?: number[];
  must_contain_any?: string[];
  expected_answer?: string | null;
  status?: EvalQuestionStatus;
}

export interface EvalConfigSpec {
  name: string;
  chunk_size_words: number;
  overlap_words: number;
  top_k: number;
  similarity_threshold: number;
  retrieval_mode: RetrievalMode;
}

export interface EvalRetrievedSource {
  rank: number;
  chunk_id: string;
  filename: string;
  page_start: number;
  page_end: number;
  score: number;
  snippet: string;
}

export interface EvalQuestionResult {
  question_id: string;
  question: string;
  answerable: boolean;
  difficulty: EvalDifficulty;
  passed: boolean;
  failure_bucket: FailureBucket;
  diagnostic: string;
  expected_filename: string | null;
  expected_pages: number[];
  retrieved_sources: EvalRetrievedSource[];
  top_score: number | null;
  precision_at_k: number | null;
  recall_at_k: number | null;
  reciprocal_rank: number | null;
  page_hit: boolean | null;
  evidence_hit: boolean | null;
  correctly_refused: boolean | null;
  generated_answer: string | null;
  citation_valid: boolean | null;
  invalid_citations: string[];
  answer_keyword_score: number | null;
  generation_ms: number | null;
  retrieval_ms: number;
  embedding_ms: number;
}

export interface EvalRunSummary {
  id: string;
  name: string;
  stage: "retrieval" | "end_to_end";
  created_at: string;
  embedding_model: string;
  embedding_dim: number;
  config: EvalConfigSpec;
  total_chunks: number;
  truncated_chunks: number;
  question_count: number;
  answerable_count: number;
  unanswerable_count: number;
  precision_at_k: number;
  recall_at_k: number;
  mrr: number;
  page_hit_rate: number | null;
  evidence_hit_rate: number | null;
  refusal_accuracy: number;
  refusal_precision: number;
  refusal_recall: number;
  retrieval_p50_ms: number;
  retrieval_p95_ms: number;
  embedding_p50_ms: number;
  citation_validity_rate: number | null;
  answer_keyword_score_avg: number | null;
  generation_p50_ms: number | null;
}

export interface EvalRunDetail extends EvalRunSummary {
  results: EvalQuestionResult[];
}
