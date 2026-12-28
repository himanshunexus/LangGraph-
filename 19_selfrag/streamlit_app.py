"""Responsive Streamlit interface with live LangGraph updates."""
from datetime import datetime
import time
from pathlib import Path

import streamlit as st
from config import DOC_PATHS, GEMINI_MODEL, INDEX_DIR
from graph import build_self_rag_graph
from ingestion import bootstrap_sample_docs, load_or_build_retriever
from config import create_chat_model, create_tavily_search

@st.cache_resource(show_spinner="Loading Nexa AI FAISS index…")
def cached_retriever(paths: tuple[str, ...], index_dir: str):
    return load_or_build_retriever(paths, index_dir=index_dir)

@st.cache_resource(show_spinner="Compiling Self-RAG graph…")
def cached_graph(paths: tuple[str, ...], index_dir: str, web: bool):
    tool = create_tavily_search() if web else None
    return build_self_rag_graph(retriever=cached_retriever(paths, index_dir), model=create_chat_model(), web_tool=tool, web_fallback=web)

def main():
    st.set_page_config(page_title="Nexa AI | Self-RAG", page_icon="✦", layout="wide")
    st.title("Nexa AI Solutions · Self-RAG")
    st.caption("A reflective assistant grounded in Nexa AI company documents.")
    with st.sidebar:
        st.subheader("Configuration")
        st.caption(f"Gemini model: `{GEMINI_MODEL}`")
        for path in DOC_PATHS: st.caption(str(path))
        web = st.toggle("Allow Tavily fallback after retry cap", value=False)
        if st.button("Bootstrap sample PDFs"):
            paths = bootstrap_sample_docs()
            st.success(f"Prepared {len(paths)} sample PDFs. Refresh if DOC_PATHS differs.")
    question = st.text_input("Ask Nexa AI", placeholder="What is included in the Growth plan?")
    run_button = st.button("Run Self-RAG", type="primary", disabled=not question.strip())
    log_box = st.empty()
    evidence_tab, relevance_tab, usefulness_tab, answer_tab = st.tabs(["Evidence quotes", "Relevance verdicts", "Usefulness reason", "Final answer"])
    panels = [evidence_tab.empty(), relevance_tab.empty(), usefulness_tab.empty(), answer_tab.empty()]
    if run_button:
        run = {"question": question, "rewrite_tries": 0}
        started = previous = time.perf_counter()
        logs = []
        status = st.status("Running reflection graph…", expanded=True)
        try:
            graph = cached_graph(tuple(map(str, DOC_PATHS)), str(INDEX_DIR), web)
            for event in graph.stream({"question":question, "retrieval_query":question, "rewrite_tries":0, "web_fallback":web}, stream_mode="updates"):
                for node, update in event.items():
                    run.update(update); now = time.perf_counter()
                    logs.append({"Time":datetime.now().astimezone().strftime("%H:%M:%S"), "Node":node, "Latency":f"{now-previous:.2f}s (+{now-started:.2f}s)", "need_retrieval":str(run.get("need_retrieval","")), "relevant_docs":str(len(run.get("relevant_docs",[]))), "is_sup":str(run.get("is_sup","")), "is_use":str(run.get("is_use","")), "rewrite_tries":str(run.get("rewrite_tries",0)), "retrieval_query":run.get("retrieval_query","")})
                    previous = now; log_box.dataframe(logs, hide_index=True, use_container_width=True)
                    with panels[0].container():
                        for quote in run.get("evidence", []): st.markdown(f"> {quote}")
                    with panels[1].container():
                        for item in run.get("relevance_verdicts", []): st.write(f"**{item['source']} · {'relevant' if item['relevant'] else 'not relevant'}** — {item['reason']}")
                    panels[2].info(run.get("reason", "Waiting for usefulness reflection…"))
                    panels[3].markdown(run.get("answer", ""))
            status.update(label="Self-RAG complete", state="complete")
        except Exception as exc:
            status.update(label="Self-RAG stopped", state="error")
            st.exception(exc)
    else:
        st.subheader("Streaming Graph Logs")
        log_box.info("Node updates and reflection decisions will appear here during a run.")

if __name__ == "__main__": main()
