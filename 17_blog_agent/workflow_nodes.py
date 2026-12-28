"""Node implementations shared by the complete blog graph."""

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from image_generation import render_image
from research import research_node
from schemas import (
    GlobalImagePlan,
    Plan,
    RouterDecision,
    State,
    Task,
    WorkerState,
)
from settings import invoke_with_transport_retry


def router_node(state: State, models: dict[str, Any]) -> dict:
    prompt = (
        "Decide whether a blog needs current web research. Select closed_book "
        "for timeless concepts, hybrid when a few current facts would help, or "
        "open_book when current sources are essential. If research is useful, "
        "provide concise search queries.\n"
        f"Topic: {state['topic']}\nAudience: {state['audience']}"
    )
    decision = invoke_with_transport_retry(
        models["router"], prompt, operation="router"
    )
    override = state.get("research_mode", "auto")
    if override in {"closed_book", "hybrid", "open_book"}:
        should_research = (
            False
            if override == "closed_book"
            else True
            if override == "open_book"
            else decision.needs_research
        )
        decision = decision.model_copy(
            update={
                "research_mode": override,
                "needs_research": should_research,
                "queries": (
                    decision.queries or [state["topic"]]
                    if should_research
                    else []
                ),
            }
        )
    return {
        "decision": decision,
        "events": [f"Routing: {decision.research_mode}."],
    }


def route_after_router(state: State) -> str:
    return "research" if state["decision"].needs_research else "orchestrator"


def make_research_node(search_tool: Any | None = None):
    def run_research(state: State) -> dict:
        return research_node(state, search_tool=search_tool)

    return run_research


def make_orchestrator_node(models: dict[str, Any]):
    def orchestrator(state: State) -> dict:
        prompt = (
            "Create a clear, logically ordered blog plan with 3 to 5 sections. "
            "Use a stable short id for each section and actionable writing "
            "instructions. Do not write the sections yet.\n"
            f"Topic: {state['topic']}\nAudience: {state['audience']}\n"
            f"Tone: {state['tone']}"
        )
        plan: Plan = invoke_with_transport_retry(
            models["planner"], prompt, operation="planner"
        )
        if not plan.tasks:
            raise ValueError("The planner returned no section tasks.")
        return {
            "plan": plan,
            "events": [f"Planning complete: {len(plan.tasks)} sections."],
        }

    return orchestrator


def fanout_workers(state: State) -> list[Send]:
    plan = state.get("plan")
    if not plan or not plan.tasks:
        raise ValueError("Cannot start section workers without a non-empty plan.")
    return [
        Send(
            "worker",
            {
                "topic": state["topic"],
                "audience": state["audience"],
                "tone": state["tone"],
                "task": task,
                "evidence": state.get("evidence", []),
            },
        )
        for task in plan.tasks
    ]


def make_worker_node(chat_model: Any):
    def worker(state: WorkerState) -> dict:
        task = Task.model_validate(state["task"])
        evidence = state.get("evidence", [])
        evidence_text = "\n".join(
            f"- {item.title}: {item.content} (URL: {item.url})"
            for item in evidence
        ) or "No web research was requested."
        answer = invoke_with_transport_retry(
            chat_model,
            [
                SystemMessage(
                    content=(
                        "Write one polished blog section in Markdown. Be accurate "
                        "and avoid inventing facts. Cite only URLs in the supplied "
                        "evidence; do not add a bibliography unless sources exist."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Article topic: {state['topic']}\n"
                        f"Audience: {state['audience']}\nTone: {state['tone']}\n"
                        f"Section: {task.title}\nInstructions: {task.instructions}\n"
                        f"Research evidence:\n{evidence_text}"
                    )
                ),
            ],
            operation=f"section writer {task.id}",
        )
        return {
            "sections": [
                {
                    "task_id": task.id,
                    "title": task.title,
                    "order": task.order,
                    "markdown": answer.content,
                }
            ],
            "events": [f"Wrote section: {task.title}."],
        }

    return worker


def merge_sections(state: State) -> dict:
    plan = state["plan"]
    sections = sorted(state.get("sections", []), key=lambda item: item["order"])
    expected = {task.id for task in plan.tasks}
    actual = {section["task_id"] for section in sections}
    if expected - actual:
        raise ValueError(f"Section workers did not return: {sorted(expected - actual)}")
    return {"events": ["Merged section drafts in planned order."]}


def make_plan_images_node(models: dict[str, Any]):
    def plan_images(state: State) -> dict:
        prompt = (
            "Plan zero to three simple supporting editorial illustrations for "
            "this blog. Use image ids and, when possible, set placement_after to "
            "one of the supplied section ids. Do not request text-heavy graphics.\n"
            f"Topic: {state['topic']}\n"
            f"Sections: {[task.model_dump() for task in state['plan'].tasks]}"
        )
        image_plan: GlobalImagePlan = invoke_with_transport_retry(
            models["image_planner"], prompt, operation="image planner"
        )
        return {
            "image_plan": image_plan,
            "events": [f"Image plan ready: {len(image_plan.images)} visuals."],
        }

    return plan_images


def generate_images(state: State) -> dict:
    title = state["plan"].title
    assets = [
        render_image(spec, title) for spec in state["image_plan"].images
    ]
    message = (
        f"Generated {len(assets)} local illustration(s)."
        if assets
        else "No illustrations were requested."
    )
    return {"image_assets": assets, "events": [message]}


def assemble_markdown(state: State) -> dict:
    title = state["plan"].title
    sections = sorted(state.get("sections", []), key=lambda item: item["order"])
    assets = state.get("image_assets", [])
    images_by_section: dict[str, list[dict]] = {}
    for asset in assets:
        images_by_section.setdefault(asset["placement_after"], []).append(asset)

    parts = [f"# {title}\n"]
    if state.get("research_warnings"):
        parts.append(
            "> Research note: " + " ".join(state["research_warnings"]) + "\n"
        )
    for section in sections:
        parts.append(f"## {section['title']}\n\n{section['markdown'].strip()}\n")
        for asset in images_by_section.pop(section["task_id"], []):
            parts.append(
                f"![{asset['alt_text']}]({asset['data_uri']})\n"
            )
    for remaining in images_by_section.values():
        for asset in remaining:
            parts.append(f"![{asset['alt_text']}]({asset['data_uri']})\n")

    return {
        "markdown": "\n".join(parts).strip() + "\n",
        "events": ["Blog Markdown assembled."],
    }
