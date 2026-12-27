"""Tests for Milestones 7 & 8: grounded prompts, citations, and refusal handling."""

from __future__ import annotations

from pathlib import Path

from backend.config import Settings
from backend.core.citations import extract_cited_labels, is_refusal_answer, validate_citations
from backend.core.embeddings import DeterministicHashEmbedder
from backend.core.llm_provider import LLMProvider
from backend.core.prompt_builder import INSUFFICIENT_EVIDENCE_MESSAGE, build_prompts
from backend.core.service import MiniRAGService
from backend.core.storage import SQLiteVectorStore
from backend.models import ChatRequest, Chunk, SearchResult


class FakeLLM(LLMProvider):
    """Test double returning a scripted response and recording call counts."""

    def __init__(self, reply: str) -> None:
        self._reply = reply
        self.calls = 0

    @property
    def provider_name(self) -> str:
        return "fake"

    @property
    def model_name(self) -> str:
        return "fake-model"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        return self._reply

    def check_health(self) -> tuple[bool, str]:
        return True, "ok"


def _sample_results() -> list[SearchResult]:
    chunk1 = Chunk(
        id="c1-id",
        document_id="doc-1",
        filename="guide.pdf",
        chunk_index=0,
        text="MiniRAG enforces a 20 MB maximum upload size for PDF and TXT files.",
        word_count=13,
        token_estimate=18,
        page_start=2,
        page_end=2,
        char_start=0,
        char_end=68,
        chunk_hash="a" * 64,
        chunking_config="w160_o32",
    )
    chunk2 = Chunk(
        id="c2-id",
        document_id="doc-1",
        filename="guide.pdf",
        chunk_index=1,
        text="Vectors are stored as float32 BLOBs inside SQLite.",
        word_count=8,
        token_estimate=11,
        page_start=3,
        page_end=4,
        char_start=69,
        char_end=120,
        chunk_hash="b" * 64,
        chunking_config="w160_o32",
    )
    return [
        SearchResult(chunk=chunk1, score=0.82, citation_label="C1"),
        SearchResult(chunk=chunk2, score=0.61, citation_label="C2"),
    ]


class TestCitationsAndPrompts:
    """Prompt tagging and citation validation tests."""

    def test_build_prompts_assigns_labels_and_page_ranges(self) -> None:
        raw = [item.model_copy(update={"citation_label": None}) for item in _sample_results()]
        sys_prompt, user_prompt, labeled = build_prompts("What is the upload limit?", raw)
        assert "ONLY using the provided context" in sys_prompt
        assert "[C1]" in user_prompt
        assert "p. 2" in user_prompt
        assert "p. 3-4" in user_prompt
        assert [r.citation_label for r in labeled] == ["C1", "C2"]

    def test_extract_and_validate_citations_flags_fabricated_tags(self) -> None:
        answer = "The limit is 20 MB [C1] and SQLite stores blobs [C2, C9]."
        assert extract_cited_labels(answer) == ["C1", "C2", "C9"]

        valid, invalid = validate_citations(answer, _sample_results())
        assert [c.label for c in valid] == ["C1", "C2"]
        assert valid[0].page_start == 2
        assert valid[1].page_start == 3
        assert valid[1].page_end == 4
        assert invalid == ["C9"]

    def test_refusal_detection(self) -> None:
        assert is_refusal_answer(INSUFFICIENT_EVIDENCE_MESSAGE) is True
        assert is_refusal_answer("The maximum size is 20 MB [C1].") is False


class TestServiceShortCircuit:
    """Verify threshold short-circuit avoids LLM calls on unsupported queries."""

    def test_empty_collection_refuses_without_calling_llm(self) -> None:
        llm = FakeLLM("should not be called")
        service = MiniRAGService(
            settings=Settings(database_path=Path(":memory:")),
            store=SQLiteVectorStore(Path(":memory:")),
            embedder=DeterministicHashEmbedder(dimension=64),
            llm_provider=llm,
        )
        res = service.answer_question(ChatRequest(query="Anything?"))
        assert res.refused is True
        assert res.refusal_reason == "empty_collection"
        assert llm.calls == 0
        service.store.close()

    def test_below_threshold_short_circuits_without_calling_llm(self) -> None:
        llm = FakeLLM("should not be called")
        service = MiniRAGService(
            settings=Settings(database_path=Path(":memory:")),
            store=SQLiteVectorStore(Path(":memory:")),
            embedder=DeterministicHashEmbedder(dimension=64),
            llm_provider=llm,
        )
        service.ingest_bytes(b"MiniRAG stores vectors in SQLite.", "notes.txt")
        res = service.answer_question(
            ChatRequest(query="zebra galaxy recipe", similarity_threshold=0.95)
        )
        assert res.refused is True
        assert res.refusal_reason == "below_similarity_threshold"
        assert llm.calls == 0
        service.store.close()

    def test_grounded_answer_returns_separated_citations(self) -> None:
        llm = FakeLLM("MiniRAG stores vectors in SQLite [C1].")
        service = MiniRAGService(
            settings=Settings(database_path=Path(":memory:")),
            store=SQLiteVectorStore(Path(":memory:")),
            embedder=DeterministicHashEmbedder(dimension=64),
            llm_provider=llm,
        )
        service.ingest_bytes(b"MiniRAG stores vectors in SQLite.", "notes.txt")
        res = service.answer_question(
            ChatRequest(query="Where does MiniRAG store vectors?", similarity_threshold=0.1)
        )
        assert res.refused is False
        assert llm.calls == 1
        assert len(res.citations) == 1
        assert res.citations[0].filename == "notes.txt"
        assert res.invalid_citations == []
        service.store.close()


class TestGroqProvider:
    """Verify GroqProvider request formatting, factory fallback, and secret safety."""

    def test_groq_requires_api_key(self) -> None:
        from backend.core.llm_provider import GroqProvider
        from backend.exceptions import ProviderError

        try:
            GroqProvider(api_key="")
            assert False, "Expected ProviderError for missing API key"
        except ProviderError as exc:
            assert "GROQ_API_KEY" in str(exc)

    def test_groq_factory_returns_unconfigured_without_key(self) -> None:
        from backend.core.llm_provider import UnconfiguredLLMProvider, create_llm_provider

        provider = create_llm_provider(Settings(llm_provider="groq", groq_api_key=None))
        assert isinstance(provider, UnconfiguredLLMProvider)
        ok, msg = provider.check_health()
        assert ok is False
        assert "GROQ_API_KEY" in msg

    def test_groq_generate_and_health_hide_secret(self, monkeypatch) -> None:
        import httpx
        from backend.core.llm_provider import GroqProvider

        captured: dict = {}

        class FakeResponse:
            status_code = 200

            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {"choices": [{"message": {"content": "Grounded via Groq [C1]."}}]}

        class FakeClient:
            def __init__(self, timeout: float) -> None:
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args) -> None:
                return None

            def post(self, url: str, headers: dict, json: dict):
                captured["url"] = url
                captured["headers"] = headers
                captured["json"] = json
                return FakeResponse()

        monkeypatch.setattr(httpx, "Client", FakeClient)
        provider = GroqProvider(api_key="gsk_test_secret", model_name="qwen/qwen3.8-27b")
        ok, status_msg = provider.check_health()
        assert ok is True
        assert "gsk_test_secret" not in status_msg

        reply = provider.generate("sys", "user")
        assert reply == "Grounded via Groq [C1]."
        assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"
        assert captured["headers"]["Authorization"] == "Bearer gsk_test_secret"
        assert "X-Title" not in captured["headers"]
        assert captured["json"]["model"] == "qwen/qwen3.8-27b"
