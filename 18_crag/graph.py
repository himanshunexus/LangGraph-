"""LangGraph wiring and cached run_crag entry point."""

from functools import lru_cache, partial
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from config import (
    DATA_DIR,
    FAISS_INDEX_DIR,
    PDF_PATHS,
    create_chat_model,
    create_tavily_search,
)
from ingestion import load_or_build_retriever
from nodes import (
    evaluate_docs_node,
    generate_node,
    no_evidence_node,
    refine_node,
    retrieve_node,
    rewrite_query_node,
    route_after_eval,
    route_crag,
    web_search_node,
)
from schemas import CRAGState, DocEvalScore, FilterDecision, RewrittenQuery


def build_crag_graph(
    *,
    retriever: Any | None = None,
    chat_model: Any | None = None,
    search_tool: Any | None = None,
):
    """Build a CRAG graph; dependencies can be injected for tests."""
    if retriever is None:
        retriever = load_or_build_retriever()
    if chat_model is None:
        chat_model = create_chat_model()
    if search_tool is None:
        search_tool = create_tavily_search()

    models = {
        "evaluator": chat_model.with_structured_output(DocEvalScore),
        "rewriter": chat_model.with_structured_output(RewrittenQuery),
        "strip_filter": chat_model.with_structured_output(FilterDecision),
    }

    builder = StateGraph(CRAGState)
    builder.add_node("retrieve", partial(retrieve_node, retriever=retriever))
    builder.add_node(
        "evaluate_docs",
        partial(evaluate_docs_node, evaluator=models["evaluator"]),
    )
    builder.add_node(
        "rewrite_query",
        partial(rewrite_query_node, rewriter=models["rewriter"]),
    )
    builder.add_node(
        "web_search",
        partial(web_search_node, search_tool=search_tool),
    )
    builder.add_node(
        "refine",
        partial(refine_node, strip_filter=models["strip_filter"]),
    )
    builder.add_node(
        "generate",
        partial(generate_node, generator=chat_model),
    )
    builder.add_node("no_evidence", no_evidence_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "evaluate_docs")
    builder.add_conditional_edges(
        "evaluate_docs",
        route_after_eval,
        {"refine": "refine", "rewrite_query": "rewrite_query"},
    )
    builder.add_edge("rewrite_query", "web_search")
    builder.add_edge("web_search", "refine")
    builder.add_conditional_edges(
        "refine",
        route_crag,
        {"generate": "generate", "no_evidence": "no_evidence"},
    )
    builder.add_edge("generate", END)
    builder.add_edge("no_evidence", END)
    return builder.compile()


@lru_cache(maxsize=4)
def _cached_graph(pdf_paths: tuple[str, ...], index_dir: str):
    retriever = load_or_build_retriever(
        pdf_paths=tuple(Path(path) for path in pdf_paths),
        index_dir=index_dir,
    )
    return build_crag_graph(retriever=retriever)


def run_crag(
    question: str,
    *,
    pdf_paths: tuple[str | Path, ...] | list[str | Path] | None = None,
    data_dir: str | Path | None = None,
) -> CRAGState:
    """Run CRAG for one question using configured or supplied PDF paths."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question must not be empty.")
    paths = tuple(
        str(Path(path).expanduser())
        for path in (PDF_PATHS if pdf_paths is None else pdf_paths)
    )
    index_dir = (
        FAISS_INDEX_DIR
        if data_dir is None
        else Path(data_dir).expanduser() / "faiss_index"
    )
    graph = _cached_graph(paths, str(index_dir))
    return graph.invoke({"question": cleaned_question})
