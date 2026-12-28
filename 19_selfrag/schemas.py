"""Structured model contracts and Self-RAG state."""
from typing import Literal, TypedDict

from langchain_core.documents import Document
from pydantic import BaseModel, Field

class RetrieveDecision(BaseModel):
    need_retrieval: bool = Field(description="Whether Nexa AI PDFs are needed to answer accurately")
    reason: str

class RelevanceDecision(BaseModel):
    relevant: bool
    reason: str

class SupportCheck(BaseModel):
    is_sup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: list[str] = Field(default_factory=list)
    reason: str

class UsefulnessCheck(BaseModel):
    is_use: Literal["useful", "not_useful"]
    reason: str

class RewrittenQuery(BaseModel):
    retrieval_query: str
    reason: str

class SelfRAGState(TypedDict, total=False):
    question: str
    retrieval_query: str
    rewrite_tries: int
    need_retrieval: bool
    docs: list[Document]
    relevant_docs: list[Document]
    context: str
    answer: str
    is_sup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: list[str]
    is_use: Literal["useful", "not_useful"]
    reason: str
    relevance_verdicts: list[dict]
    web_fallback: bool
