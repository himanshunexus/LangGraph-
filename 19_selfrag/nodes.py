"""Self-RAG graph nodes with injectable model and retriever dependencies."""
from __future__ import annotations

import random
import time
from typing import Any

import httpx
import requests
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from config import MAX_RETRIES
from schemas import RelevanceDecision, RetrieveDecision, RewrittenQuery, SelfRAGState, SupportCheck, UsefulnessCheck

TRANSIENT = (httpx.RemoteProtocolError, httpx.ReadError, httpx.ConnectError, requests.exceptions.ConnectionError, requests.exceptions.Timeout)

def invoke_retry(runnable: Any, prompt: Any, label: str) -> Any:
    for attempt in range(MAX_RETRIES):
        try:
            return runnable.invoke(prompt)
        except TRANSIENT as exc:
            if attempt == MAX_RETRIES - 1:
                raise
            time.sleep(min(0.4 * 2**attempt + random.random() * 0.15, 5))
        except ValueError as exc:
            if attempt == MAX_RETRIES - 1 or not any(x in str(exc).lower() for x in ("429", "500", "502", "503", "504")):
                raise
            time.sleep(min(0.4 * 2**attempt, 5))

def decide_retrieval(state: SelfRAGState, *, model: Any) -> dict:
    structured = model.with_structured_output(RetrieveDecision)
    result: RetrieveDecision = invoke_retry(structured, f"Decide if the question needs Nexa AI company-specific PDF facts. Retrieve for company, policy, product, pricing, or details that must be verified. Question: {state['question']}", "retrieval decision")
    return {"need_retrieval": result.need_retrieval, "reason": result.reason, "retrieval_query": state.get("question", "")}

def route_after_decision(state: SelfRAGState) -> str:
    return "retrieve" if state.get("need_retrieval", True) else "generate_direct"

def generate_direct(state: SelfRAGState, *, model: Any) -> dict:
    answer = invoke_retry(model, [SystemMessage(content="Answer general questions clearly. Do not invent Nexa AI-specific facts; say when you do not know."), HumanMessage(content=state["question"])], "direct generation")
    return {"answer": str(answer.content), "context": ""}

def retrieve(state: SelfRAGState, *, retriever: Any) -> dict:
    return {"docs": retriever.invoke(state.get("retrieval_query") or state["question"])}

def filter_relevant_docs(state: SelfRAGState, *, model: Any) -> dict:
    relevant, verdicts = [], []
    grader = model.with_structured_output(RelevanceDecision)
    for doc in state.get("docs", []):
        result: RelevanceDecision = invoke_retry(grader, f"Is this document passage relevant to answering the question? Return verdict and concise reason.\nQuestion: {state['question']}\nPassage: {doc.page_content}", "relevance grading")
        verdicts.append({"source": doc.metadata.get("source", "unknown"), "relevant": result.relevant, "reason": result.reason, "text": doc.page_content})
        if result.relevant:
            relevant.append(doc)
    return {"relevant_docs": relevant, "relevance_verdicts": verdicts, "context": "\n\n".join(d.page_content for d in relevant)}

def generate_from_context(state: SelfRAGState, *, model: Any) -> dict:
    if not state.get("relevant_docs"):
        return {"answer": "", "reason": "No relevant Nexa AI passages were retrieved."}
    result = invoke_retry(model, [SystemMessage(content="Answer using only the provided Nexa AI evidence. Cite source filenames in square brackets. If evidence is incomplete, say so."), HumanMessage(content=f"Question: {state['question']}\nEvidence:\n{state['context']}")], "context generation")
    return {"answer": str(result.content)}

def check_support(state: SelfRAGState, *, model: Any) -> dict:
    checker = model.with_structured_output(SupportCheck)
    result: SupportCheck = invoke_retry(checker, f"Assess whether the draft is fully_supported, partially_supported, or no_support using only the evidence. Include short evidence quotes and a reason.\nQuestion: {state['question']}\nEvidence:\n{state.get('context','')}\nDraft:\n{state.get('answer','')}", "support reflection")
    return {"is_sup": result.is_sup, "evidence": result.evidence, "reason": result.reason}

def route_after_support(state: SelfRAGState) -> str:
    if state.get("is_sup") == "fully_supported": return "check_usefulness"
    return "no_answer_found" if state.get("rewrite_tries", 0) >= MAX_RETRIES else "revise_answer"

def revise_answer(state: SelfRAGState, *, model: Any) -> dict:
    tries = state.get("rewrite_tries", 0) + 1
    result = invoke_retry(model, f"Revise the draft to address the support review. Use only evidence, remove unsupported claims, and state uncertainty.\nQuestion: {state['question']}\nEvidence: {state.get('context','')}\nDraft: {state.get('answer','')}\nReview: {state.get('reason','')}", "answer revision")
    return {"answer": str(result.content), "rewrite_tries": tries}

def check_usefulness(state: SelfRAGState, *, model: Any) -> dict:
    checker = model.with_structured_output(UsefulnessCheck)
    result: UsefulnessCheck = invoke_retry(checker, f"Is this answer useful, clear, and responsive? Return useful or not_useful and a short reason.\nQuestion: {state['question']}\nAnswer: {state.get('answer','')}", "usefulness reflection")
    return {"is_use": result.is_use, "reason": result.reason}

def route_after_usefulness(state: SelfRAGState) -> str:
    if state.get("is_use") == "useful": return "end"
    return "no_answer_found" if state.get("rewrite_tries", 0) >= MAX_RETRIES else "rewrite_query"

def rewrite_query(state: SelfRAGState, *, model: Any) -> dict:
    tries = state.get("rewrite_tries", 0) + 1
    rewriter = model.with_structured_output(RewrittenQuery)
    result: RewrittenQuery = invoke_retry(rewriter, f"Rewrite the retrieval query to find missing evidence for the question. Keep it concise.\nQuestion: {state['question']}\nPrevious query: {state.get('retrieval_query','')}\nReview: {state.get('reason','')}", "query rewrite")
    return {"retrieval_query": result.retrieval_query, "rewrite_tries": tries, "need_retrieval": True}

def no_answer_found(state: SelfRAGState, *, web_tool: Any = None, allow_web: bool = False) -> dict:
    if allow_web and web_tool is not None:
        response = invoke_retry(web_tool, {"query": state["question"]}, "Tavily fallback")
        results = response.get("results", []) if isinstance(response, dict) else []
        snippets = "\n".join(str(x.get("content", "")) for x in results if x.get("content"))
        if snippets:
            return {"answer": f"I could not verify this from Nexa AI PDFs. Optional web results:\n\n{snippets}", "reason": "Nexa AI document evidence was insufficient; Tavily fallback was enabled."}
    return {"answer": "I could not find enough supported evidence in the Nexa AI documents to answer reliably.", "reason": "Retry limit reached or evidence remained insufficient."}
