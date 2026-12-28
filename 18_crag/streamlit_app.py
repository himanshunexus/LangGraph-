"""Streamlit UI for live, inspectable Corrective RAG runs."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time
from typing import Any

import streamlit as st

from config import FAISS_INDEX_DIR, GEMINI_MODEL, PDF_PATHS
from graph import build_crag_graph
from ingestion import load_or_build_retriever


@st.cache_resource(show_spinner="Loading the FAISS index and retriever...")
def cached_retriever(pdf_paths: tuple[str, ...], index_dir: str):
    return load_or_build_retriever(
        pdf_paths=tuple(Path(path) for path in pdf_paths),
        index_dir=Path(index_dir),
    )


@st.cache_resource(show_spinner="Preparing the CRAG graph...")
def cached_graph(pdf_paths: tuple[str, ...], index_dir: str):
    retriever = cached_retriever(pdf_paths, index_dir)
    return build_crag_graph(retriever=retriever)


def source_label(doc: Any) -> str:
    metadata = getattr(doc, "metadata", {}) or {}
    source = metadata.get("source") or metadata.get("file_path") or "source unavailable"
    page = metadata.get("page")
    return f"{source}, page {int(page) + 1}" if page is not None else str(source)


def render_documents(panel: Any, docs: list[Any], *, mode: str) -> None:
    with panel.container():
        if not docs:
            st.caption("Waiting for this graph stage to produce results.")
            return
        for index, doc in enumerate(docs, start=1):
            metadata = getattr(doc, "metadata", {}) or {}
            heading = f"{index}. {source_label(doc)}"
            if mode == "scores" and "crag_score" in metadata:
                heading += f" · score {metadata['crag_score']:.2f}"
            with st.expander(heading, expanded=index == 1):
                st.write(getattr(doc, "page_content", str(doc)))
                if mode == "scores":
                    st.caption(f"Reason: {metadata.get('crag_reason', 'No reason recorded.')}")


def render_run_panels(
    log_panel: Any,
    docs_panel: Any,
    evaluation_panel: Any,
    strips_panel: Any,
    answer_panel: Any,
    run: dict[str, Any],
) -> None:
    state = run.get("state", {})
    logs = run.get("logs", [])
    if logs:
        log_panel.dataframe(logs, hide_index=True, use_container_width=True)
    else:
        log_panel.info("Graph events will appear here as each node completes.")

    render_documents(docs_panel, state.get("docs", []), mode="plain")
    render_documents(
        evaluation_panel,
        state.get("evaluated_docs", []),
        mode="scores",
    )
    render_documents(strips_panel, state.get("kept_strips", []), mode="plain")
    with answer_panel.container():
        answer = state.get("answer")
        if answer:
            st.markdown(answer)
            if state.get("refined_context"):
                with st.expander("Grounding context passed to the answer model"):
                    st.text(state["refined_context"])
        elif run.get("error"):
            st.error(run["error"])
        else:
            st.caption("The grounded answer will appear after refinement and generation.")


def log_entry(node: str, state: dict[str, Any], started: float, previous: float) -> dict[str, str]:
    elapsed = time.perf_counter() - started
    duration = time.perf_counter() - previous
    verdict = state.get("verdict", "")
    decision = ""
    if node == "evaluate_docs":
        route = "refine" if verdict == "correct" else "rewrite_query"
        decision = f"{verdict} → {route}"
    elif node == "refine":
        route = "generate" if state.get("refined_context", "").strip() else "no_evidence"
        decision = f"{route}; kept {len(state.get('kept_strips', []))} strips"
    elif node == "no_evidence":
        decision = "no grounded evidence; return fallback"

    return {
        "Timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "Node": node,
        "Elapsed": f"+{elapsed:.2f}s (node {duration:.2f}s)",
        "Verdict / route": decision,
        "web_query": state.get("web_query", ""),
        "kept_strips": str(len(state["kept_strips"])) if "kept_strips" in state else "",
    }


def main() -> None:
    st.set_page_config(page_title="CRAG Research Assistant", page_icon="📚", layout="wide")
    st.title("Corrective RAG Research Assistant")
    st.caption("Ask a question and follow retrieval, grading, web fallback, refinement, and generation live.")

    st.subheader("Active configuration")
    st.text_input("PDF_PATHS", value=", ".join(str(path) for path in PDF_PATHS), disabled=True)
    st.text_input("GEMINI_MODEL", value=GEMINI_MODEL, disabled=True)

    if not PDF_PATHS:
        st.error(
            "PDF_PATHS is empty. Run `python scripts/download_pdfs.py` or set "
            "PDF_PATHS in 18_crag/.env before asking a question."
        )
        return

    pdf_key = tuple(str(path) for path in PDF_PATHS)
    index_dir = str(FAISS_INDEX_DIR)
    question_form = st.form("question_form")
    with question_form:
        question = st.text_input(
            "Question",
            value="What are the main ideas behind retrieval-augmented generation?",
        )
        submitted = st.form_submit_button("Run CRAG query", type="primary")

    st.subheader("Streaming Graph Logs")
    log_panel = st.empty()
    retrieved_tab, evaluation_tab, strips_tab, answer_tab = st.tabs(
        ["Retrieved docs", "Evaluation scores / reasons", "Kept sentence strips", "Final grounded answer"]
    )
    with retrieved_tab:
        docs_panel = st.empty()
    with evaluation_tab:
        evaluation_panel = st.empty()
    with strips_tab:
        strips_panel = st.empty()
    with answer_tab:
        answer_panel = st.empty()

    if submitted:
        if not question.strip():
            st.error("Enter a question before starting the graph.")
        else:
            run: dict[str, Any] = {"state": {"question": question.strip()}, "logs": []}
            st.session_state["crag_last_run"] = run
            render_run_panels(
                log_panel,
                docs_panel,
                evaluation_panel,
                strips_panel,
                answer_panel,
                run,
            )
            started = time.perf_counter()
            previous = started
            try:
                graph = cached_graph(pdf_key, index_dir)
                for update in graph.stream(
                    {"question": question.strip()},
                    stream_mode="updates",
                ):
                    for node, changes in update.items():
                        run["state"].update(changes)
                        entry = log_entry(node, run["state"], started, previous)
                        previous = time.perf_counter()
                        run["logs"].append(entry)
                        st.session_state["crag_last_run"] = run
                        render_run_panels(
                            log_panel,
                            docs_panel,
                            evaluation_panel,
                            strips_panel,
                            answer_panel,
                            run,
                        )
            except Exception as error:
                run["error"] = str(error)
                st.session_state["crag_last_run"] = run
                render_run_panels(
                    log_panel,
                    docs_panel,
                    evaluation_panel,
                    strips_panel,
                    answer_panel,
                    run,
                )
                st.exception(error)
    elif "crag_last_run" in st.session_state:
        render_run_panels(
            log_panel,
            docs_panel,
            evaluation_panel,
            strips_panel,
            answer_panel,
            st.session_state["crag_last_run"],
        )
    else:
        render_run_panels(
            log_panel,
            docs_panel,
            evaluation_panel,
            strips_panel,
            answer_panel,
            {"state": {}, "logs": []},
        )


if __name__ == "__main__":
    main()
