"""Pydantic model contracts and LangGraph state for corrective RAG."""

from typing import Literal, TypedDict

from langchain_core.documents import Document
from pydantic import BaseModel, Field


class FilterDecision(BaseModel):
    keep: bool = Field(description="Whether this sentence supports answering the question")
    reason: str = Field(description="Brief relevance or grounding explanation")


class DocEvalScore(BaseModel):
    score: float = Field(ge=0.0, le=1.0, description="Relevance score from 0 to 1")
    reason: str


class RewrittenQuery(BaseModel):
    search_query: str = Field(description="Short standalone web search query")
    requires_recency: bool = Field(
        default=False,
        description="Whether the question depends on up-to-date information",
    )
    recency_constraint: str = Field(
        default="",
        description="A concise freshness constraint when current information is needed",
    )


class CRAGState(TypedDict, total=False):
    question: str
    docs: list[Document]
    evaluated_docs: list[Document]
    good_docs: list[Document]
    web_query: str
    web_docs: list[Document]
    verdict: Literal["correct", "incorrect", "ambiguous"]
    reason: str
    strips: list[Document]
    kept_strips: list[Document]
    refined_context: str
    answer: str
