import importlib
import sys
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class FakeModel:
    def __init__(self):
        self.calls = []

    def invoke(self, messages):
        self.calls.append(list(messages))
        if len(messages) == 1 and isinstance(messages[0], HumanMessage):
            prompt = messages[0].content
            if prompt.startswith("Update the running conversation summary."):
                return AIMessage(content="Summary: user is learning LangGraph.")
        return AIMessage(content=f"Test reply {len(self.calls)}")


def test_in_memory_checkpointer_keeps_threads_isolated():
    demo = importlib.import_module("01_in_memory_checkpointer")
    model = FakeModel()
    graph = demo.build_graph(model, InMemorySaver())
    thread_1 = {"configurable": {"thread_id": "test-thread-1"}}
    thread_2 = {"configurable": {"thread_id": "test-thread-2"}}

    first = graph.invoke(
        {"messages": [("human", "My name is Mahi.")]},
        config=thread_1,
    )
    second = graph.invoke(
        {"messages": [("human", "What is my name?")]},
        config=thread_1,
    )
    isolated = graph.invoke(
        {"messages": [("human", "What is my name?")]},
        config=thread_2,
    )

    assert len(first["messages"]) == 2
    assert len(second["messages"]) == 4
    assert len(isolated["messages"]) == 2


def test_postgres_graph_can_be_built_with_an_in_memory_saver():
    demo = importlib.import_module("02_postgres_persistence")
    graph = demo.build_graph(FakeModel(), InMemorySaver())

    result = graph.invoke(
        {"messages": [("human", "Hello")]},
        config={"configurable": {"thread_id": "postgres-graph-test"}},
    )

    assert result["messages"][-1].content.startswith("Test reply")


def test_trimming_sends_fewer_messages_without_deleting_graph_history(capsys):
    demo = importlib.import_module("03_trim_messages")
    model = FakeModel()
    graph = demo.build_graph(model, InMemorySaver())
    config = {"configurable": {"thread_id": "trim-test"}}

    for index in range(6):
        result = graph.invoke(
            {
                "messages": [
                    HumanMessage(content=f"Question {index}. " + "context " * 100)
                ]
            },
            config=config,
        )

    assert len(result["messages"]) == 12
    assert len(model.calls[-1]) < len(result["messages"])
    assert "Messages in state:" in capsys.readouterr().out


def test_delete_messages_keeps_the_last_four_after_threshold():
    demo = importlib.import_module("04_delete_messages")
    graph = demo.build_graph(FakeModel(), InMemorySaver())
    config = {"configurable": {"thread_id": "delete-test"}}

    for index in range(6):
        result = graph.invoke(
            {"messages": [HumanMessage(content=f"Message {index}")]},
            config=config,
        )

    assert len(result["messages"]) == 4
    assert [message.content for message in result["messages"][::2]] == [
        "Message 4",
        "Message 5",
    ]


def test_summarization_saves_summary_and_removes_older_messages():
    demo = importlib.import_module("05_summarization_workflow")
    model = FakeModel()
    graph = demo.build_graph(model, InMemorySaver())
    config = {"configurable": {"thread_id": "summary-test"}}

    for index in range(4):
        result = graph.invoke(
            {"messages": [HumanMessage(content=f"Question {index}")]},
            config=config,
        )

    assert result["summary"] == "Summary: user is learning LangGraph."
    assert len(result["messages"]) == 2
    for index in range(4, 7):
        result = graph.invoke(
            {"messages": [HumanMessage(content=f"Question {index}")]},
            config=config,
        )

    summary_calls = [
        messages
        for messages in model.calls
        if len(messages) == 1
        and isinstance(messages[0], HumanMessage)
        and messages[0].content.startswith("Update the running conversation summary.")
    ]
    assert len(summary_calls) == 2
    assert "Existing summary:\nSummary: user is learning LangGraph." in (
        summary_calls[-1][0].content
    )
    assert len(result["messages"]) == 2

    graph.invoke(
        {"messages": [HumanMessage(content="What am I learning?")]},
        config=config,
    )
    assert any(
        isinstance(message, SystemMessage)
        and "Conversation summary:" in message.content
        for message in model.calls[-1]
    )
