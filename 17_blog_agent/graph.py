"""Complete research-aware blog workflow with parallel writing and reducer subgraph."""

from typing import Any

from langgraph.graph import END, START, StateGraph

from schemas import ReducerState, State
from settings import create_chat_model
from workflow_nodes import (
    assemble_markdown,
    fanout_workers,
    generate_images,
    make_orchestrator_node,
    make_plan_images_node,
    make_research_node,
    make_worker_node,
    merge_sections,
    route_after_router,
    router_node,
)


def _make_models(chat_model: Any) -> dict[str, Any]:
    from schemas import GlobalImagePlan, Plan, RouterDecision

    return {
        "router": chat_model.with_structured_output(RouterDecision),
        "planner": chat_model.with_structured_output(Plan),
        "image_planner": chat_model.with_structured_output(GlobalImagePlan),
    }


def build_reducer_subgraph(models: dict[str, Any]):
    """Join worker output, plan/render visuals, and assemble the article."""
    builder = StateGraph(ReducerState)
    builder.add_node("merge_sections", merge_sections)
    builder.add_node("plan_images", make_plan_images_node(models))
    builder.add_node("generate_images", generate_images)
    builder.add_node("assemble_markdown", assemble_markdown)
    builder.add_edge(START, "merge_sections")
    builder.add_edge("merge_sections", "plan_images")
    builder.add_edge("plan_images", "generate_images")
    builder.add_edge("generate_images", "assemble_markdown")
    builder.add_edge("assemble_markdown", END)
    return builder.compile()


def build_blog_graph(chat_model: Any | None = None, search_tool: Any | None = None):
    """Build the end-to-end graph; clients can be injected for offline tests."""
    chat_model = chat_model or create_chat_model()
    models = _make_models(chat_model)
    reducer = build_reducer_subgraph(models)

    builder = StateGraph(State)
    builder.add_node("router", lambda state: router_node(state, models))
    builder.add_node("research", make_research_node(search_tool))
    builder.add_node("orchestrator", make_orchestrator_node(models))
    builder.add_node("worker", make_worker_node(chat_model))

    def run_reducer(state: State) -> dict:
        # Project only the reducer inputs so its internal state is not re-added
        # to the parent graph's append-only lists.
        result = reducer.invoke(
            {
                "topic": state["topic"],
                "plan": state["plan"],
                "sections": state.get("sections", []),
                "image_assets": [],
                "events": [],
            }
        )
        return {
            "markdown": result["markdown"],
            "image_assets": result.get("image_assets", []),
            "events": result.get("events", []),
        }

    builder.add_node("reducer", run_reducer)

    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        route_after_router,
        {"research": "research", "orchestrator": "orchestrator"},
    )
    builder.add_edge("research", "orchestrator")
    builder.add_conditional_edges("orchestrator", fanout_workers)
    builder.add_edge("worker", "reducer")
    builder.add_edge("reducer", END)
    return builder.compile()


if __name__ == "__main__":
    topic = input("Blog topic: ").strip()
    if not topic:
        raise ValueError("Enter a topic before starting.")
    output = build_blog_graph().invoke(
        {
            "topic": topic,
            "audience": "curious beginners",
            "tone": "clear and helpful",
            "research_mode": "auto",
        }
    )
    print(output["markdown"])
