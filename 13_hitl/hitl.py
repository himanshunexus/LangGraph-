from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt


DEFAULT_MODEL = "gemini-3.5-flash-lite"
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(WORKSPACE_ROOT / ".env")
load_dotenv(Path(__file__).resolve().parent / ".env")


class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def create_model():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Gemini API key is missing. Set GEMINI_API_KEY in 13_hitl/.env "
            "or the workspace-root .env."
        )
    return ChatGoogleGenerativeAI(
        model=DEFAULT_MODEL,
        google_api_key=api_key,
        vertexai=False,
    )


def build_question_approval_graph(model=None, checkpointer=None):
    """Pause for human approval before asking Gemini to answer a question."""
    llm = model or create_model()

    def answer_after_approval(state: ChatState) -> dict[str, list[AnyMessage]]:
        question = state["messages"][-1].content
        decision = interrupt(
            {
                "type": "question_approval",
                "reason": "Gemini is about to answer this question.",
                "question": question,
                "instruction": "Approve or reject the question.",
            }
        )
        if not isinstance(decision, dict) or decision.get("approved") is not True:
            return {
                "messages": [
                    AIMessage(content="This question was not approved, so I did not answer it.")
                ]
            }

        response = llm.invoke(state["messages"])
        return {"messages": [response]}

    builder = StateGraph(ChatState)
    builder.add_node("answer_after_approval", answer_after_approval)
    builder.add_edge(START, "answer_after_approval")
    builder.add_edge("answer_after_approval", END)
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


@tool
def purchase_stock(symbol: str, quantity: int) -> dict:
    """Request approval for a simulated stock purchase; this never places a real order."""
    normalized_symbol = symbol.strip().upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,9}", normalized_symbol):
        raise ValueError("Enter a valid stock ticker symbol.")
    if isinstance(quantity, bool) or not 1 <= quantity <= 10_000:
        raise ValueError("Quantity must be an integer from 1 to 10,000.")

    decision = interrupt(
        {
            "type": "stock_purchase_approval",
            "action": "simulated_stock_purchase",
            "symbol": normalized_symbol,
            "quantity": quantity,
            "message": (
                f"Approve a demo order for {quantity} shares of "
                f"{normalized_symbol}? No real trade will be placed."
            ),
        }
    )
    if isinstance(decision, dict) and decision.get("approved") is True:
        return {
            "status": "simulated_approved",
            "symbol": normalized_symbol,
            "quantity": quantity,
            "message": "Demo approval recorded. No real stock order was placed.",
        }
    return {
        "status": "cancelled",
        "symbol": normalized_symbol,
        "quantity": quantity,
        "message": "The simulated stock purchase was declined. No order was placed.",
    }


def build_stock_approval_graph(model=None, checkpointer=None):
    """Build a tool-calling graph whose purchase tool pauses for human approval."""
    llm = model or create_model()
    tools = [purchase_stock]
    llm_with_tools = llm.bind_tools(tools)

    def chat_node(state: ChatState) -> dict[str, list[AnyMessage]]:
        response = llm_with_tools.invoke(
            [
                SystemMessage(
                    content=(
                        "You are a helpful stock-market demo assistant. Call "
                        "purchase_stock only when the user explicitly asks to stage a "
                        "purchase. The tool pauses for human approval. This demo never "
                        "places real stock orders; never claim that a real trade occurred."
                    )
                ),
                *state["messages"],
            ]
        )
        return {"messages": [response]}

    builder = StateGraph(ChatState)
    builder.add_node("chat", chat_node)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "chat")
    builder.add_conditional_edges("chat", tools_condition)
    builder.add_edge("tools", "chat")
    return builder.compile(checkpointer=checkpointer or InMemorySaver())
