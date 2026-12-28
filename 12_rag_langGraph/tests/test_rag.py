from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from rag import (
    build_graph,
    calculator,
    create_retrieval_tool,
    get_stock_price,
    load_pdf_chunks,
    web_search,
)


def test_load_pdf_rejects_non_pdf_data():
    with pytest.raises(ValueError, match="valid PDF"):
        load_pdf_chunks(b"not a PDF", "notes.pdf")


def test_load_pdf_rejects_empty_data():
    with pytest.raises(ValueError, match="empty"):
        load_pdf_chunks(b"", "notes.pdf")


def test_retrieval_tool_includes_source_page():
    retriever = SimpleNamespace(
        invoke=lambda query: [
            SimpleNamespace(
                page_content="LangGraph models workflows as graphs.",
                metadata={"source": "guide.pdf", "page": 2},
            )
        ]
    )
    result = create_retrieval_tool(retriever).invoke({"query": "What is LangGraph?"})
    assert "[Source: guide.pdf, page 3]" in result
    assert "models workflows as graphs" in result


def test_calculator_returns_result_and_rejects_division_by_zero():
    assert calculator.invoke(
        {"first_num": 12, "second_num": 15, "operation": "multiply"}
    )["result"] == 180
    assert calculator.invoke(
        {"first_num": 12, "second_num": 15, "operation": "times"}
    )["operation"] == "multiply"
    with pytest.raises(ValueError, match="Division by zero"):
        calculator.invoke(
            {"first_num": 4, "second_num": 0, "operation": "divide"}
        )


def test_stock_tool_rejects_invalid_symbol_before_request():
    with pytest.raises(ValueError, match="valid stock ticker"):
        get_stock_price.invoke({"symbol": "AAPL/../invalid"})


def test_web_search_formats_results(monkeypatch):
    class FakeDDGS:
        def __init__(self, timeout):
            assert timeout == 10

        def text(self, query, max_results):
            assert query == "LangGraph"
            assert max_results == 5
            return [{"title": "Guide", "body": "Graph workflows", "href": "https://example.com"}]

    monkeypatch.setattr("rag.DDGS", FakeDDGS)
    result = web_search.invoke({"query": "LangGraph"})
    assert "Guide" in result
    assert "https://example.com" in result


def test_graph_routes_retrieval_results_back_to_the_model():
    retriever = SimpleNamespace(
        invoke=lambda query: [
            SimpleNamespace(
                page_content="The paper describes a new language model.",
                metadata={"source": "paper.pdf", "page": 0},
            )
        ]
    )

    class FakeModel:
        def __init__(self):
            self.calls = 0

        def bind_tools(self, tools):
            self.tools = tools
            return self

        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_uploaded_pdf",
                            "args": {"query": "What is described?"},
                            "id": "call-search",
                            "type": "tool_call",
                        }
                    ],
                )
            return AIMessage(content="It describes a new language model.")

    model = FakeModel()
    graph = build_graph(retriever, api_key="test-key", model=model)
    result = graph.invoke({"messages": [HumanMessage(content="Summarize the PDF")]})

    assert result["messages"][-1].content == "It describes a new language model."
    assert model.calls == 2
