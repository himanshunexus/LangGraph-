from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from hitl import build_question_approval_graph, build_stock_approval_graph


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = 0
        self.last_messages = None

    def bind_tools(self, tools):
        self.tools = tools
        return self

    def invoke(self, messages):
        self.calls += 1
        self.last_messages = messages
        return next(self.responses)


def test_question_graph_pauses_then_rejects_without_calling_model():
    model = FakeModel([AIMessage(content="This should not be called.")])
    graph = build_question_approval_graph(model, InMemorySaver())
    config = {"configurable": {"thread_id": "question-reject"}}

    paused = graph.invoke(
        {"messages": [HumanMessage(content="Explain gradient descent.")]},
        config=config,
    )
    assert paused["__interrupt__"][0].value["question"] == "Explain gradient descent."

    result = graph.invoke(Command(resume={"approved": False}), config=config)

    assert "not approved" in result["messages"][-1].content.lower()
    assert model.calls == 0


def test_question_graph_calls_model_after_approval():
    model = FakeModel([AIMessage(content="A simple explanation.")])
    graph = build_question_approval_graph(model, InMemorySaver())
    config = {"configurable": {"thread_id": "question-approve"}}
    graph.invoke(
        {"messages": [HumanMessage(content="Explain gradient descent.")]},
        config=config,
    )

    result = graph.invoke(Command(resume={"approved": True}), config=config)

    assert result["messages"][-1].content == "A simple explanation."
    assert model.calls == 1


def test_stock_tool_pauses_and_returns_declined_result_on_rejection():
    model = FakeModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "purchase_stock",
                        "args": {"symbol": "AAPL", "quantity": 5},
                        "id": "purchase-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The simulated request was declined; no order was placed."),
        ]
    )
    graph = build_stock_approval_graph(model, InMemorySaver())
    config = {"configurable": {"thread_id": "stock-reject"}}

    paused = graph.invoke(
        {"messages": [HumanMessage(content="Stage a purchase of 5 AAPL shares.")]},
        config=config,
    )
    approval = paused["__interrupt__"][0].value
    assert approval["symbol"] == "AAPL"
    assert approval["quantity"] == 5
    assert "No real trade" in approval["message"]

    result = graph.invoke(Command(resume={"approved": False}), config=config)

    tool_result = next(message for message in result["messages"] if isinstance(message, ToolMessage))
    assert "cancelled" in tool_result.content
    assert "no order was placed" in result["messages"][-1].content.lower()
    assert model.calls == 2


def test_stock_tool_approval_records_only_a_simulated_order():
    model = FakeModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "purchase_stock",
                        "args": {"symbol": "MSFT", "quantity": 2},
                        "id": "purchase-2",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Demo approval recorded. No real trade was placed."),
        ]
    )
    graph = build_stock_approval_graph(model, InMemorySaver())
    config = {"configurable": {"thread_id": "stock-approve"}}
    graph.invoke(
        {"messages": [HumanMessage(content="Stage a purchase of 2 MSFT shares.")]},
        config=config,
    )

    result = graph.invoke(Command(resume={"approved": True}), config=config)

    tool_result = next(message for message in result["messages"] if isinstance(message, ToolMessage))
    assert "simulated_approved" in tool_result.content
    assert "No real trade" in result["messages"][-1].content
