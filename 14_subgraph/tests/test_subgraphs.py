import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from subgraphs import (
    MODEL_NAME,
    build_isolated_parent_graph,
    build_shared_parent_graph,
    create_model,
)


class FakeGemini:
    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        instruction = messages[0].content
        text = messages[-1].content
        self.calls.append((instruction, text))
        if "Translate" in instruction:
            return AIMessage(content=f"Hindi translation of: {text}")
        return AIMessage(content=f"English answer to: {text}")


def test_isolated_state_wrapper_maps_parent_and_subgraph_values():
    model = FakeGemini()
    graph = build_isolated_parent_graph(model, InMemorySaver())
    config = {"configurable": {"thread_id": "isolated-test"}}

    result = graph.invoke(
        {"question": "Why do plants need sunlight?"},
        config=config,
    )

    assert result["english_answer"] == (
        "English answer to: Why do plants need sunlight?"
    )
    assert result["hindi_answer"] == (
        "Hindi translation of: English answer to: Why do plants need sunlight?"
    )
    assert "input_text" not in result
    assert "translated_text" not in result
    assert graph.get_state(config).values == result


def test_shared_state_subgraph_updates_parent_state_directly():
    model = FakeGemini()
    graph = build_shared_parent_graph(model, InMemorySaver())
    config = {"configurable": {"thread_id": "shared-test"}}

    result = graph.invoke(
        {"question": "Why do plants need sunlight?"},
        config=config,
    )

    assert set(result) == {"question", "english_answer", "hindi_answer"}
    assert result["hindi_answer"].startswith("Hindi translation of:")
    assert graph.get_state(config).values == result


def test_subgraph_streaming_includes_namespaced_child_updates():
    for name, build in (
        ("isolated-stream", build_isolated_parent_graph),
        ("shared-stream", build_shared_parent_graph),
    ):
        graph = build(FakeGemini(), InMemorySaver())
        config = {"configurable": {"thread_id": name}}

        updates = list(
            graph.stream(
                {"question": "Why do plants need sunlight?"},
                config=config,
                stream_mode="updates",
                subgraphs=True,
            )
        )

        assert any(
            namespace and "translate_text" in update
            for namespace, update in updates
        )


@pytest.mark.parametrize("key_name", ["GOOGLE_API_KEY", "GEMINI_API_KEY"])
def test_model_uses_gemini_key_aliases_and_fixed_model(monkeypatch, key_name):
    captured = {}

    def fake_chat_model(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv(key_name, "test-key")
    monkeypatch.setattr("subgraphs.ChatGoogleGenerativeAI", fake_chat_model)

    create_model()

    assert captured["model"] == MODEL_NAME == "gemini-3.5-flash-lite"
    assert captured["google_api_key"] == "test-key"
    assert captured["vertexai"] is False
