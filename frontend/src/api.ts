import type {
  ChatRequest,
  ChatResponse,
  Chunk,
  DocumentRecord,
  EvalConfigSpec,
  EvalQuestion,
  EvalQuestionCreate,
  EvalQuestionStatus,
  EvalRunDetail,
  EvalRunSummary,
  HealthResponse,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");
const WORKSPACE_TOKEN_KEY = "minirag_workspace_token";

let memoryToken: string | null = null;
let workspaceInitPromise: Promise<string | null> | null = null;

function readStoredToken(): string | null {
  if (memoryToken) return memoryToken;
  try {
    const val = window.localStorage.getItem(WORKSPACE_TOKEN_KEY);
    if (val) {
      memoryToken = val;
      return val;
    }
  } catch {
    // Storage unavailable (private mode / blocked).
  }
  return null;
}

function writeStoredToken(token: string | null): void {
  memoryToken = token;
  try {
    if (token) {
      window.localStorage.setItem(WORKSPACE_TOKEN_KEY, token);
    } else {
      window.localStorage.removeItem(WORKSPACE_TOKEN_KEY);
    }
  } catch {
    // Ignore storage failures cleanly.
  }
}

async function createAnonymousWorkspace(): Promise<string | null> {
  try {
    const res = await fetch(`${API_BASE}/api/workspaces`, { method: "POST" });
    if (!res.ok) return null;
    const data = await res.json();
    if (typeof data?.token === "string" && data.token.length >= 16) {
      writeStoredToken(data.token);
      return data.token;
    }
    return null;
  } catch {
    return null;
  }
}

/** Ensure an anonymous capability token exists for isolated workspace access. */
async function ensureWorkspaceToken(): Promise<string | null> {
  const existing = readStoredToken();
  if (existing) return existing;
  if (!workspaceInitPromise) {
    workspaceInitPromise = createAnonymousWorkspace().finally(() => {
      workspaceInitPromise = null;
    });
  }
  return workspaceInitPromise;
}

async function parseError(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (typeof body?.detail === "string") {
      return body.detail;
    }
    return `Request failed with status ${response.status}.`;
  } catch {
    return `Request failed with status ${response.status}.`;
  }
}

async function apiFetch(path: string, init: RequestInit = {}, retryOn401 = true): Promise<Response> {
  const token = await ensureWorkspaceToken();
  const headers = new Headers(init.headers);
  if (token) {
    headers.set("X-Workspace-Token", token);
  }
  const res = await fetch(`${API_BASE}${path}`, { ...init, headers });

  if (res.status === 401 && retryOn401) {
    // Expired or invalid workspace session — rotate cleanly once.
    writeStoredToken(null);
    const fresh = await ensureWorkspaceToken();
    if (fresh) {
      const retryHeaders = new Headers(init.headers);
      retryHeaders.set("X-Workspace-Token", fresh);
      return fetch(`${API_BASE}${path}`, { ...init, headers: retryHeaders });
    }
  }
  return res;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchDocuments(): Promise<DocumentRecord[]> {
  const res = await apiFetch("/api/documents");
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function uploadDocument(
  file: File,
  onProgress?: (percent: number) => void
): Promise<DocumentRecord> {
  const token = await ensureWorkspaceToken();

  return new Promise<DocumentRecord>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE}/api/documents/upload`);
    if (token) {
      xhr.setRequestHeader("X-Workspace-Token", token);
    }

    if (onProgress && xhr.upload) {
      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable && event.total > 0) {
          onProgress(Math.min(100, Math.round((event.loaded / event.total) * 100)));
        }
      };
    }

    xhr.onload = () => {
      let body: Record<string, unknown> | null = null;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        body = null;
      }
      if (xhr.status >= 200 && xhr.status < 300 && body) {
        resolve(body as unknown as DocumentRecord);
      } else {
        const msg =
          typeof body?.detail === "string"
            ? body.detail
            : `Upload failed with status ${xhr.status}.`;
        if (xhr.status === 401) {
          writeStoredToken(null);
        }
        reject(new Error(msg));
      }
    };

    xhr.onerror = () => {
      reject(new Error("Network error while uploading. Verify the backend is reachable."));
    };

    const form = new FormData();
    form.append("file", file);
    xhr.send(form);
  });
}

export async function deleteDocument(documentId: string): Promise<void> {
  const res = await apiFetch(`/api/documents/${encodeURIComponent(documentId)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export async function fetchDocumentChunks(documentId: string): Promise<Chunk[]> {
  const res = await apiFetch(
    `/api/documents/${encodeURIComponent(documentId)}/chunks?limit=200`
  );
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function openDocumentFile(documentId: string, page?: number): Promise<void> {
  const res = await apiFetch(`/api/documents/${encodeURIComponent(documentId)}/file`);
  if (!res.ok) throw new Error(await parseError(res));
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const hash = page && page >= 1 ? `#page=${page}` : "";
  window.open(`${url}${hash}`, "_blank", "noopener,noreferrer");
  window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

export async function sendChat(payload: ChatRequest): Promise<ChatResponse> {
  const res = await apiFetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export function formatPages(pageStart: number, pageEnd: number): string {
  return pageStart === pageEnd ? `p. ${pageStart}` : `p. ${pageStart}–${pageEnd}`;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

/* -------------------------------------------------------------------------- */
/* Evaluation Lab API                                                         */
/* -------------------------------------------------------------------------- */

export async function fetchEvalQuestions(
  status?: EvalQuestionStatus
): Promise<EvalQuestion[]> {
  const qs = status ? `?status=${encodeURIComponent(status)}` : "";
  const res = await apiFetch(`/api/eval/questions${qs}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function createEvalQuestion(
  payload: EvalQuestionCreate
): Promise<EvalQuestion> {
  const res = await apiFetch("/api/eval/questions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function updateEvalQuestion(
  id: string,
  payload: Partial<EvalQuestionCreate>
): Promise<EvalQuestion> {
  const res = await apiFetch(`/api/eval/questions/${encodeURIComponent(id)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteEvalQuestion(id: string): Promise<void> {
  const res = await apiFetch(`/api/eval/questions/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export async function generateDraftEvalQuestions(payload: {
  document_ids: string[] | null;
  max_chunks: number;
}): Promise<EvalQuestion[]> {
  const res = await apiFetch("/api/eval/questions/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function runRetrievalEval(payload: {
  document_ids: string[] | null;
  configs: EvalConfigSpec[];
}): Promise<EvalRunDetail[]> {
  const res = await apiFetch("/api/eval/runs/retrieval", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function runEndToEndEval(payload: {
  document_ids: string[] | null;
  config: EvalConfigSpec;
}): Promise<EvalRunDetail> {
  const res = await apiFetch("/api/eval/runs/end-to-end", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchEvalRuns(): Promise<EvalRunSummary[]> {
  const res = await apiFetch("/api/eval/runs");
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchEvalRun(runId: string): Promise<EvalRunDetail> {
  const res = await apiFetch(`/api/eval/runs/${encodeURIComponent(runId)}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteEvalRun(runId: string): Promise<void> {
  const res = await apiFetch(`/api/eval/runs/${encodeURIComponent(runId)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export async function downloadEvalExport(
  runId: string,
  format: "json" | "csv",
  filenameBase?: string
): Promise<void> {
  const res = await apiFetch(
    `/api/eval/runs/${encodeURIComponent(runId)}/export?format=${format}`
  );
  if (!res.ok) throw new Error(await parseError(res));
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${(filenameBase ?? runId).replace(/[^A-Za-z0-9_-]/g, "_")}.${format}`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 5_000);
}
