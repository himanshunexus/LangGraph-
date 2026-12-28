from __future__ import annotations

import os
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph


MODEL_NAME = "gemini-3.5-flash-lite"
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(WORKSPACE_ROOT / ".env")
load_dotenv(Path(__file__).resolve().parent / ".env")


class SubState(TypedDict):
    input_text: str
    translated_text: str


class ParentState(TypedDict):
    question: str
    english_answer: str
    hindi_answer: str


class SharedState(TypedDict):
    question: str
    english_answer: str
    hindi_answer: str


def create_model():
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Gemini API key is missing. Set GOOGLE_API_KEY or GEMINI_API_KEY "
            "in 14_subgraph/.env or the workspace-root .env."
        )
    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=api_key,
        vertexai=False,
    )


def _message_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return str(content)


def _generate_answer(model, question: str) -> str:
    response = model.invoke(
        [
            SystemMessage(
                content=(
                    "Answer the user's question clearly in English. "
                    "Return only the answer."
                )
            ),
            HumanMessage(content=question),
        ]
    )
    return _message_text(response.content)


def _translate_to_hindi(model, english_text: str) -> str:
    response = model.invoke(
        [
            SystemMessage(
                content=(
                    "Translate the provided English text into natural Hindi. "
                    "Preserve its meaning and return only the Hindi translation."
                )
            ),
            HumanMessage(content=english_text),
        ]
    )
    return _message_text(response.content)


def build_isolated_parent_graph(model=None, checkpointer=None):
    """Build a parent graph that explicitly maps state into and out of a subgraph."""
    llm = model or create_model()

    def generate_answer(state: ParentState) -> dict[str, str]:
        return {
            "english_answer": _generate_answer(llm, state["question"]),
        }

    def translate_text(state: SubState) -> dict[str, str]:
        return {
            "translated_text": _translate_to_hindi(llm, state["input_text"]),
        }

    subgraph_builder = StateGraph(SubState)
    subgraph_builder.add_node("translate_text", translate_text)
    subgraph_builder.add_edge(START, "translate_text")
    subgraph_builder.add_edge("translate_text", END)
    subgraph = subgraph_builder.compile()

    def translate(
        parent_state: ParentState,
        config: RunnableConfig,
    ) -> dict[str, str]:
        result = subgraph.invoke(
            {"input_text": parent_state["english_answer"]},
            config=config,
        )
        return {"hindi_answer": result["translated_text"]}

    parent_builder = StateGraph(ParentState)
    parent_builder.add_node("generate_answer", generate_answer)
    parent_builder.add_node("translate", translate)
    parent_builder.add_edge(START, "generate_answer")
    parent_builder.add_edge("generate_answer", "translate")
    parent_builder.add_edge("translate", END)
    parent_graph = parent_builder.compile(
        checkpointer=checkpointer if checkpointer is not None else InMemorySaver()
    )
    return parent_graph


def build_shared_parent_graph(model=None, checkpointer=None):
    """Build a parent graph that attaches a subgraph using the shared state schema."""
    llm = model or create_model()

    def generate_answer(state: SharedState) -> dict[str, str]:
        return {
            "english_answer": _generate_answer(llm, state["question"]),
        }

    def translate_text(state: SharedState) -> dict[str, str]:
        return {
            "hindi_answer": _translate_to_hindi(llm, state["english_answer"]),
        }

    subgraph_builder = StateGraph(SharedState)
    subgraph_builder.add_node("translate_text", translate_text)
    subgraph_builder.add_edge(START, "translate_text")
    subgraph_builder.add_edge("translate_text", END)
    subgraph_shared = subgraph_builder.compile()

    parent_builder = StateGraph(SharedState)
    parent_builder.add_node("generate_answer", generate_answer)
    parent_builder.add_node("translate", subgraph_shared)
    parent_builder.add_edge(START, "generate_answer")
    parent_builder.add_edge("generate_answer", "translate")
    parent_builder.add_edge("translate", END)
    parent_graph = parent_builder.compile(
        checkpointer=checkpointer if checkpointer is not None else InMemorySaver()
    )
    return parent_graph


def main() -> None:
    model = create_model()
    question = "Why is drinking clean water important?"
    examples = (
        ("Isolated-state subgraph", build_isolated_parent_graph(model)),
        ("Shared-state subgraph", build_shared_parent_graph(model)),
    )

    for index, (name, graph) in enumerate(examples, start=1):
        config = {"configurable": {"thread_id": f"subgraph-demo-{index}"}}
        result = graph.invoke({"question": question}, config=config)
        print(f"\n{name}")
        print(f"question: {result['question']}")
        print(f"english_answer: {result['english_answer']}")
        print(f"hindi_answer: {result['hindi_answer']}")


if __name__ == "__main__":
    main()
