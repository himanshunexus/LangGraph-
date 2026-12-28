"""Stages 2-3: richer planning, research routing, and Tavily evidence."""

import sys
from pathlib import Path
from typing import Annotated, TypedDict
import operator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.graph import END, START, StateGraph

from research import research_node
from schemas import EvidenceItem, Plan, RouterDecision
from settings import create_chat_model, invoke_with_transport_retry


class ResearchStageState(TypedDict, total=False):
    topic: str
    audience: str
    tone: str
    research_mode: str
    decision: RouterDecision
    plan: Plan
    evidence: Annotated[list[EvidenceItem], operator.add]
    research_warnings: Annotated[list[str], operator.add]


def build_graph(model=None, search_tool=None):
    model = model or create_chat_model()
    router = model.with_structured_output(RouterDecision)
    planner = model.with_structured_output(Plan)

    def decide(state: ResearchStageState) -> dict:
        decision = invoke_with_transport_retry(
            router,
            "Choose closed_book, hybrid, or open_book. Use web research for "
            "time-sensitive or source-dependent claims. Return concise queries. "
            f"Topic: {state['topic']}",
            operation="stage 2 router",
        )
        override = state.get("research_mode", "auto")
        if override in {"closed_book", "hybrid", "open_book"}:
            needs_research = (
                False
                if override == "closed_book"
                else True
                if override == "open_book"
                else decision.needs_research
            )
            decision = decision.model_copy(
                update={
                    "research_mode": override,
                    "needs_research": needs_research,
                    "queries": (
                        decision.queries or [state["topic"]]
                        if needs_research
                        else []
                    ),
                }
            )
        return {"decision": decision}

    def run_research(state: ResearchStageState) -> dict:
        return research_node(state, search_tool=search_tool)

    def plan(state: ResearchStageState) -> dict:
        result = invoke_with_transport_retry(
            planner,
            "Create a logical 3-5 section blog outline. Give every section a "
            "stable id and detailed writing instructions. "
            f"Topic: {state['topic']}; audience: {state.get('audience', 'general')}; "
            f"tone: {state.get('tone', 'clear and helpful')}.",
            operation="stage 2 planner",
        )
        return {"plan": result}

    def research_branch(state: ResearchStageState) -> str:
        return "research" if state["decision"].needs_research else "plan"

    builder = StateGraph(ResearchStageState)
    builder.add_node("router", decide)
    builder.add_node("research", run_research)
    builder.add_node("plan", plan)
    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router", research_branch, {"research": "research", "plan": "plan"}
    )
    builder.add_edge("research", "plan")
    builder.add_edge("plan", END)
    return builder.compile()


if __name__ == "__main__":
    topic = input("Blog topic: ").strip()
    if not topic:
        raise ValueError("Enter a topic before starting.")
    result = build_graph().invoke(
        {
            "topic": topic,
            "audience": "curious beginners",
            "tone": "clear and friendly",
            "research_mode": "auto",
        }
    )
    print(result["plan"].model_dump_json(indent=2))
    print(f"Unique sources: {len(result.get('evidence', []))}")
