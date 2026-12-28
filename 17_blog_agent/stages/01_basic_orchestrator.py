"""Stage 1: plan sections, fan out workers, and join Markdown."""

import sys
from pathlib import Path
from typing import Annotated, TypedDict
import operator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from schemas import Plan, Task
from settings import create_chat_model, invoke_with_transport_retry


class BasicState(TypedDict, total=False):
    topic: str
    plan: Plan
    sections: Annotated[list[dict], operator.add]
    markdown: str


def build_graph(model=None):
    model = model or create_chat_model()
    planner = model.with_structured_output(Plan)

    def orchestrator(state: BasicState) -> dict:
        plan = invoke_with_transport_retry(
            planner,
            "Plan three blog sections with ids, titles, writing instructions, "
            f"and order. Topic: {state['topic']}",
            operation="stage 1 planner",
        )
        if not plan.tasks:
            raise ValueError("The planner returned no section tasks.")
        return {"plan": plan}

    def fanout(state: BasicState) -> list[Send]:
        return [
            Send("worker", {"topic": state["topic"], "task": task})
            for task in state["plan"].tasks
        ]

    def worker(state: dict) -> dict:
        task = Task.model_validate(state["task"])
        result = invoke_with_transport_retry(
            model,
            f"Write a concise Markdown blog section about {state['topic']}. "
            f"Heading: {task.title}. Instructions: {task.instructions}",
            operation=f"stage 1 section writer {task.id}",
        )
        return {
            "sections": [
                {
                    "task_id": task.id,
                    "title": task.title,
                    "order": task.order,
                    "markdown": result.content,
                }
            ]
        }

    def join(state: BasicState) -> dict:
        sections = sorted(state.get("sections", []), key=lambda item: item["order"])
        return {
            "markdown": "\n\n".join(
                f"## {section['title']}\n\n{section['markdown']}"
                for section in sections
            )
        }

    builder = StateGraph(BasicState)
    builder.add_node("orchestrator", orchestrator)
    builder.add_node("worker", worker)
    builder.add_node("join", join)
    builder.add_edge(START, "orchestrator")
    builder.add_conditional_edges("orchestrator", fanout)
    builder.add_edge("worker", "join")
    builder.add_edge("join", END)
    return builder.compile()


if __name__ == "__main__":
    topic = input("Blog topic: ").strip()
    if not topic:
        raise ValueError("Enter a topic before starting.")
    result = build_graph().invoke({"topic": topic})
    print(result["markdown"])
