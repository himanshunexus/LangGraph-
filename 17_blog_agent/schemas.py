"""Typed data contracts shared by the blog-writing graphs."""

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field, model_validator


class Task(BaseModel):
    id: str = Field(description="Stable short identifier, such as introduction")
    title: str = Field(description="Section heading")
    instructions: str = Field(description="What this section should explain")
    order: int = Field(ge=0, description="Position of the section in the article")


class Plan(BaseModel):
    title: str
    tasks: list[Task] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def task_ids_and_order_are_unique(self) -> "Plan":
        ids = [task.id for task in self.tasks]
        orders = [task.order for task in self.tasks]
        if len(ids) != len(set(ids)):
            raise ValueError("Every planned section must have a unique id.")
        if len(orders) != len(set(orders)):
            raise ValueError("Every planned section must have a unique order.")
        return self


class RouterDecision(BaseModel):
    research_mode: Literal["closed_book", "hybrid", "open_book"]
    needs_research: bool
    queries: list[str] = Field(default_factory=list, max_length=5)
    reasoning: str


class EvidenceItem(BaseModel):
    title: str
    url: str
    content: str
    score: float | None = None


class EvidencePack(BaseModel):
    items: list[EvidenceItem] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ImageSpec(BaseModel):
    image_id: str = Field(description="Short unique identifier for this image")
    alt_text: str
    prompt: str = Field(description="Visual concept and composition")
    placement_after: str = Field(
        default="end",
        description="Task id after which to place this image, or 'end'",
    )


class GlobalImagePlan(BaseModel):
    images: list[ImageSpec] = Field(default_factory=list, max_length=3)


class State(TypedDict, total=False):
    topic: str
    audience: str
    tone: str
    research_mode: str
    decision: RouterDecision
    plan: Plan
    evidence: Annotated[list[EvidenceItem], operator.add]
    research_warnings: Annotated[list[str], operator.add]
    sections: Annotated[list[dict], operator.add]
    merged_sections: str
    image_plan: GlobalImagePlan
    image_assets: Annotated[list[dict], operator.add]
    markdown: str
    events: Annotated[list[str], operator.add]


class WorkerState(TypedDict, total=False):
    topic: str
    audience: str
    tone: str
    task: Task | dict
    evidence: list[EvidenceItem]
    sections: Annotated[list[dict], operator.add]
    events: Annotated[list[str], operator.add]


class ReducerState(TypedDict, total=False):
    topic: str
    plan: Plan
    sections: Annotated[list[dict], operator.add]
    merged_sections: str
    image_plan: GlobalImagePlan
    image_assets: Annotated[list[dict], operator.add]
    markdown: str
    events: Annotated[list[str], operator.add]
