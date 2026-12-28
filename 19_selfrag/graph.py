"""LangGraph orchestration for Nexa AI Self-RAG."""
from typing import Any, Iterator
from langgraph.graph import END, START, StateGraph

from config import DOC_PATHS, INDEX_DIR, MAX_RETRIES, create_chat_model, create_tavily_search
from ingestion import load_or_build_retriever
from nodes import check_support, check_usefulness, decide_retrieval, filter_relevant_docs, generate_direct, generate_from_context, no_answer_found, retrieve, revise_answer, rewrite_query, route_after_decision, route_after_support, route_after_usefulness
from schemas import SelfRAGState

def build_self_rag_graph(*, retriever: Any, model: Any, web_tool: Any = None, web_fallback: bool = False):
    builder = StateGraph(SelfRAGState)
    builder.add_node("decide_retrieval", lambda s: decide_retrieval(s, model=model))
    builder.add_node("generate_direct", lambda s: generate_direct(s, model=model))
    builder.add_node("retrieve", lambda s: retrieve(s, retriever=retriever))
    builder.add_node("filter_relevant_docs", lambda s: filter_relevant_docs(s, model=model))
    builder.add_node("generate_from_context", lambda s: generate_from_context(s, model=model))
    builder.add_node("check_support", lambda s: check_support(s, model=model))
    builder.add_node("revise_answer", lambda s: revise_answer(s, model=model))
    builder.add_node("check_usefulness", lambda s: check_usefulness(s, model=model))
    builder.add_node("rewrite_query", lambda s: rewrite_query(s, model=model))
    builder.add_node("no_answer_found", lambda s: no_answer_found(s, web_tool=web_tool, allow_web=web_fallback))
    builder.add_edge(START, "decide_retrieval")
    builder.add_conditional_edges("decide_retrieval", route_after_decision, {"retrieve":"retrieve", "generate_direct":"generate_direct"})
    builder.add_edge("retrieve", "filter_relevant_docs")
    builder.add_conditional_edges("filter_relevant_docs", lambda s: "generate_from_context" if s.get("relevant_docs") else ("no_answer_found" if s.get("rewrite_tries",0) >= MAX_RETRIES else "rewrite_query"), {"generate_from_context":"generate_from_context", "rewrite_query":"rewrite_query", "no_answer_found":"no_answer_found"})
    builder.add_edge("generate_from_context", "check_support")
    builder.add_conditional_edges("check_support", route_after_support, {"check_usefulness":"check_usefulness", "revise_answer":"revise_answer", "no_answer_found":"no_answer_found"})
    builder.add_edge("revise_answer", "check_support")
    builder.add_conditional_edges("check_usefulness", route_after_usefulness, {"end":END, "rewrite_query":"rewrite_query", "no_answer_found":"no_answer_found"})
    builder.add_edge("rewrite_query", "retrieve")
    builder.add_edge("generate_direct", END)
    builder.add_edge("no_answer_found", END)
    return builder.compile()

def _make_graph(paths=DOC_PATHS, index_dir=INDEX_DIR, web_fallback=False):
    from config import create_chat_model
    retriever = load_or_build_retriever(paths, index_dir=index_dir)
    model = create_chat_model()
    web = create_tavily_search() if web_fallback else None
    return build_self_rag_graph(retriever=retriever, model=model, web_tool=web, web_fallback=web_fallback)

def stream_self_rag(question: str, *, graph: Any = None, paths=DOC_PATHS, index_dir=INDEX_DIR, web_fallback: bool = False) -> Iterator[dict]:
    if graph is None: graph = _make_graph(paths, index_dir, web_fallback)
    return graph.stream({"question": question.strip(), "retrieval_query": question.strip(), "rewrite_tries": 0, "web_fallback": web_fallback}, stream_mode="updates")

def run_self_rag(question: str, *, graph: Any = None, paths=DOC_PATHS, index_dir=INDEX_DIR, web_fallback: bool = False) -> SelfRAGState:
    if not question.strip(): raise ValueError("Question must not be empty.")
    if graph is None: graph = _make_graph(paths, index_dir, web_fallback)
    return graph.invoke({"question": question.strip(), "retrieval_query": question.strip(), "rewrite_tries": 0, "web_fallback": web_fallback})
