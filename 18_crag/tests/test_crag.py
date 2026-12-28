import sys
from pathlib import Path

import httpx
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.tools import ToolException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import invoke_with_retry
from graph import build_crag_graph
from ingestion import load_faiss_index, split_documents
from nodes import evaluate_docs_node, web_search_node
from schemas import DocEvalScore, FilterDecision, RewrittenQuery


class FakeStructuredRunnable:
    def __init__(self, schema, parent):
        self.schema = schema
        self.parent = parent

    def invoke(self, _prompt):
        if self.schema is DocEvalScore:
            score = self.parent.scores.pop(0)
            return DocEvalScore(score=score, reason="Test relevance score.")
        if self.schema is RewrittenQuery:
            return RewrittenQuery(
                search_query="recent CRAG research",
                requires_recency=True,
                recency_constraint="published this year",
            )
        if self.schema is FilterDecision:
            return FilterDecision(keep=True, reason="Supports the question.")
        raise AssertionError(f"Unexpected output schema: {self.schema}")


class FakeChatModel:
    def __init__(self, scores=()):
        self.scores = list(scores)
        self.answer_context = ""

    def with_structured_output(self, schema):
        return FakeStructuredRunnable(schema, self)

    def invoke(self, messages):
        self.answer_context = str(messages[-1].content)
        return AIMessage(content="Answer based on the supplied evidence.")


class FakeRetriever:
    def __init__(self, docs):
        self.docs = docs

    def invoke(self, _question):
        return self.docs


class FakeSearch:
    def __init__(self, results=()):
        self.results = list(results)
        self.queries = []

    def invoke(self, request):
        self.queries.append(request["query"])
        return {"results": self.results}


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[float(len(text)), float(sum(map(ord, text)) % 101)] for text in texts]

    def embed_query(self, text):
        return [float(len(text)), float(sum(map(ord, text)) % 101)]


def test_threshold_boundaries_are_strict():
    evaluator = FakeChatModel(scores=[0.7, 0.3]).with_structured_output(DocEvalScore)
    result = evaluate_docs_node(
        {
            "question": "What is CRAG?",
            "docs": [
                Document(page_content="Upper boundary.", metadata={"source": "a.pdf"}),
                Document(page_content="Lower boundary.", metadata={"source": "b.pdf"}),
            ],
        },
        evaluator=evaluator,
    )

    assert result["verdict"] == "ambiguous"
    assert [doc.metadata["source"] for doc in result["good_docs"]] == ["a.pdf"]


def test_correct_retrieval_skips_web_and_answers_from_local_evidence():
    model = FakeChatModel(scores=[0.9])
    search = FakeSearch()
    graph = build_crag_graph(
        retriever=FakeRetriever(
            [Document(page_content="Gradient descent updates parameters using gradients.", metadata={"source": "ml.pdf", "page": 0})]
        ),
        chat_model=model,
        search_tool=search,
    )
    result = graph.invoke({"question": "How does gradient descent update parameters?"})

    assert result["verdict"] == "correct"
    assert search.queries == []
    assert result["kept_strips"]
    assert "ml.pdf" in result["refined_context"]
    assert "Gradient descent updates parameters using gradients." in model.answer_context


def test_ambiguous_retrieval_combines_local_and_web_evidence():
    model = FakeChatModel(scores=[0.5])
    search = FakeSearch(
        [
            {
                "title": "Current CRAG source",
                "url": "https://example.test/crag",
                "content": "CRAG uses web evidence when local retrieval is uncertain.",
            }
        ]
    )
    graph = build_crag_graph(
        retriever=FakeRetriever(
            [Document(page_content="Local passage gives partial context.", metadata={"source": "book.pdf", "page": 2})]
        ),
        chat_model=model,
        search_tool=search,
    )
    result = graph.invoke({"question": "Explain current CRAG retrieval behavior."})

    assert result["verdict"] == "ambiguous"
    assert search.queries == ["recent CRAG research published this year"]
    assert any(strip.metadata.get("source") == "book.pdf" for strip in result["kept_strips"])
    assert any(
        strip.metadata.get("source") == "https://example.test/crag"
        for strip in result["kept_strips"]
    )


def test_empty_retrieval_and_web_results_return_insufficient_evidence():
    model = FakeChatModel()
    graph = build_crag_graph(
        retriever=FakeRetriever([]),
        chat_model=model,
        search_tool=FakeSearch(),
    )
    result = graph.invoke({"question": "What is the latest CRAG paper?"})

    assert result["verdict"] == "incorrect"
    assert result["web_docs"] == []
    assert result["answer"].startswith("I could not find enough relevant evidence")


def test_incorrect_retrieval_refines_web_docs_only():
    search = FakeSearch(
        [
            {
                "title": "Web source",
                "url": "https://example.test/answer",
                "content": "The web source has the relevant answer.",
            }
        ]
    )
    graph = build_crag_graph(
        retriever=FakeRetriever(
            [Document(page_content="Irrelevant local text.", metadata={"source": "book.pdf"})]
        ),
        chat_model=FakeChatModel(scores=[0.1]),
        search_tool=search,
    )
    result = graph.invoke({"question": "What does the web source say?"})

    assert result["verdict"] == "incorrect"
    assert result["kept_strips"]
    assert all(
        strip.metadata.get("source") == "https://example.test/answer"
        for strip in result["kept_strips"]
    )


def test_tavily_empty_results_tool_error_becomes_empty_web_docs():
    class NoResultsSearch:
        def invoke(self, _request):
            raise ToolException("No search results found for query.")

    result = web_search_node(
        {"web_query": "no results", "reason": "Local retrieval was weak."},
        search_tool=NoResultsSearch(),
    )

    assert result["web_docs"] == []
    assert "Tavily returned no results" in result["reason"]


def test_transport_and_tavily_rate_limit_retries(monkeypatch):
    monkeypatch.setattr("config.time.sleep", lambda _delay: None)

    class FlakyRunnable:
        calls = 0

        def invoke(self, _input):
            self.calls += 1
            if self.calls == 1:
                raise httpx.RemoteProtocolError("server disconnected")
            return "ok"

    runnable = FlakyRunnable()
    assert invoke_with_retry(runnable, {}, operation="test") == "ok"
    assert runnable.calls == 2

    class RateLimitedRunnable:
        calls = 0

        def invoke(self, _input):
            self.calls += 1
            if self.calls == 1:
                raise ValueError("Error 429: rate limited")
            return "ok"

    rate_limited = RateLimitedRunnable()
    assert invoke_with_retry(
        rate_limited,
        {},
        operation="Tavily search",
        retry_tavily_status=True,
    ) == "ok"
    assert rate_limited.calls == 2


def test_exhausted_transport_retries_reraise_original_error(monkeypatch):
    monkeypatch.setattr("config.time.sleep", lambda _delay: None)

    class OfflineRunnable:
        def invoke(self, _input):
            raise httpx.ConnectError("network unavailable")

    with pytest.raises(httpx.ConnectError, match="network unavailable"):
        invoke_with_retry(
            OfflineRunnable(),
            {},
            operation="test",
            max_attempts=1,
        )


def test_non_transient_tavily_error_is_not_retried():
    class InvalidKeyRunnable:
        calls = 0

        def invoke(self, _input):
            self.calls += 1
            raise ValueError("Error 401: invalid API key")

    runnable = InvalidKeyRunnable()
    with pytest.raises(ValueError, match="401"):
        invoke_with_retry(
            runnable,
            {},
            operation="Tavily search",
            retry_tavily_status=True,
        )
    assert runnable.calls == 1


def test_chunks_and_saved_faiss_index_round_trip(tmp_path):
    source = Document(
        page_content="CRAG grades retrieval. It filters evidence before generation.",
        metadata={"source": "test.pdf", "page": 0},
    )
    chunks = split_documents([source], chunk_size=28, chunk_overlap=4)
    store = build_test_faiss(chunks, tmp_path, FakeEmbeddings())
    loaded = load_faiss_index(index_dir=tmp_path, embeddings=FakeEmbeddings())

    assert len(chunks) > 1
    assert loaded.similarity_search("filters evidence", k=1)
    assert (tmp_path / "index.faiss").is_file()
    assert store.index.ntotal == len(chunks)


def build_test_faiss(chunks, index_dir, embeddings):
    from langchain_community.vectorstores import FAISS

    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(str(index_dir))
    return store
