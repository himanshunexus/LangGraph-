import html
import os

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from rag import DEFAULT_MODEL, build_graph, create_retriever


st.set_page_config(page_title="Document Chat | LangGraph", page_icon="📚", layout="wide")

st.markdown(
    """
    <style>
    :root { color-scheme: dark; }
    html, body, [data-testid="stAppViewContainer"], .stApp {
        background: #0F172A !important;
        color: #F8FAFC !important;
    }
    [data-testid="stMain"], [data-testid="stMainBlockContainer"] {
        background: #0F172A;
        color: #F8FAFC;
    }
    [data-testid="stHeader"], [data-testid="stBottom"],
    [data-testid="stBottomBlockContainer"] {
        background: #0F172A !important;
    }
    [data-testid="stSidebar"] {
        background: #111827 !important;
        border-right: 1px solid #334155;
    }
    .stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3,
    [data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p {
        color: #F8FAFC;
    }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3, [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: #F3F4F6 !important;
    }
    [data-testid="stCaptionContainer"], .stCaption {
        color: #9CA3AF !important;
    }
    [data-testid="stChatMessage"] {
        background: #1E293B !important;
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 1rem;
        line-height: 1.6;
    }
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] span {
        color: #F8FAFC !important;
        line-height: 1.6;
    }
    [data-testid="stChatInput"] {
        background: #1E293B !important;
        border: 1px solid #475569 !important;
        border-radius: 14px !important;
    }
    [data-testid="stChatInput"] textarea,
    .stTextInput input, .stTextArea textarea {
        background: #1E293B !important;
        color: #F8FAFC !important;
        border-color: #475569 !important;
        border-radius: 12px !important;
    }
    [data-testid="stChatInput"] textarea::placeholder,
    .stTextInput input::placeholder, .stTextArea textarea::placeholder {
        color: #9CA3AF !important;
        opacity: 1;
    }
    [data-testid="stFileUploaderDropzone"] {
        background: #1E293B !important;
        border: 1px dashed #64748B !important;
        border-radius: 14px !important;
    }
    [data-testid="stFileUploaderDropzone"] *,
    [data-testid="stFileUploader"] label {
        color: #F3F4F6 !important;
    }
    .stButton > button, [data-testid="stFileUploader"] button {
        background: #1E293B !important;
        color: #F8FAFC !important;
        border: 1px solid #475569 !important;
        border-radius: 12px !important;
        transition: background-color 120ms ease, border-color 120ms ease;
    }
    .stButton > button:hover, [data-testid="stFileUploader"] button:hover {
        background: #334155 !important;
        border-color: #38BDF8 !important;
        color: #FFFFFF !important;
    }
    .stButton > button:focus-visible,
    [data-testid="stChatInput"] button:focus-visible {
        outline: 2px solid #38BDF8 !important;
        outline-offset: 2px;
    }
    .stButton > button[kind="primary"],
    .stButton > button[data-testid="stBaseButton-primary"] {
        background: #2563EB !important;
        border-color: #3B82F6 !important;
        color: #FFFFFF !important;
    }
    .stButton > button[kind="primary"]:hover,
    .stButton > button[data-testid="stBaseButton-primary"]:hover {
        background: #1D4ED8 !important;
        border-color: #60A5FA !important;
    }
    [data-testid="stChatInput"] button {
        color: #F8FAFC !important;
    }
    [data-testid="stChatInput"] button:hover {
        color: #38BDF8 !important;
    }
    [data-testid="stAlert"] {
        background: #1E293B !important;
        border: 1px solid #475569 !important;
        border-radius: 12px !important;
    }
    [data-testid="stAlert"] p, [data-testid="stAlert"] span {
        color: #F8FAFC !important;
    }
    .rag-error {
        background: rgba(239, 68, 68, 0.15);
        border: 1px solid #EF4444;
        border-radius: 12px;
        color: #FECACA;
        line-height: 1.5;
        margin: 0.5rem 0;
        padding: 0.8rem 1rem;
    }
    [data-testid="stDivider"] { border-color: #334155 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


def show_error(message: str) -> None:
    st.markdown(
        f'<div class="rag-error" role="alert">{html.escape(message)}</div>',
        unsafe_allow_html=True,
    )


st.title("📚 Document Chat")
st.caption("Ask about your PDF, search the web, calculate, or check a stock quote.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "document_name" not in st.session_state:
    st.session_state.document_name = None

with st.sidebar:
    st.header("Your PDF")
    uploaded_pdf = st.file_uploader("Upload a text-based PDF", type=["pdf"])
    if st.button("Index PDF", type="primary", use_container_width=True):
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            show_error(
                "Add GEMINI_API_KEY to 12_rag_langGraph/.env or the workspace .env."
            )
        elif uploaded_pdf is None:
            show_error("Choose a PDF before indexing.")
        else:
            try:
                with st.spinner("Reading the PDF and creating its search index..."):
                    st.session_state.retriever = create_retriever(
                        uploaded_pdf.getvalue(),
                        uploaded_pdf.name,
                        api_key,
                    )
                st.session_state.document_name = uploaded_pdf.name
                st.success(f"Indexed {uploaded_pdf.name}")
            except Exception as exc:
                show_error(f"Could not index this PDF: {exc}")

    if st.session_state.document_name:
        st.caption(f"Indexed: {st.session_state.document_name}")
        if st.button("Remove indexed PDF", use_container_width=True):
            st.session_state.retriever = None
            st.session_state.document_name = None
            st.rerun()
    else:
        st.info("Index a PDF to ask document-specific questions.")

    if st.button("New chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("**Try asking**")
    st.markdown(
        "- What is the main idea of this PDF?\n"
        "- Summarize the key points with page citations.\n"
        "- What is 144 divided by 12?\n"
        "- What is Apple's latest stock price?\n"
        "- Search the web for the latest LangGraph release."
    )

for message in st.session_state.messages:
    role = "assistant" if isinstance(message, AIMessage) else "user"
    with st.chat_message(role):
        st.markdown(message.content)

prompt = st.chat_input("Ask a question...")
if prompt:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        show_error(
            "Add GEMINI_API_KEY to 12_rag_langGraph/.env or the workspace .env."
        )
    else:
        st.session_state.messages.append(HumanMessage(content=prompt))
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                if st.session_state.retriever is None:
                    st.info(
                        "No PDF is indexed. I can still help with calculations "
                        "and stock quotes."
                    )
                with st.spinner("Thinking..."):
                    graph = build_graph(
                        st.session_state.retriever,
                        api_key=api_key,
                        model_name=os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
                    )
                    result = graph.invoke({"messages": st.session_state.messages})
                answer = result["messages"][-1].content
                if isinstance(answer, list):
                    answer = "\n".join(
                        part["text"]
                        for part in answer
                        if isinstance(part, dict) and isinstance(part.get("text"), str)
                    )
                if not isinstance(answer, str) or not answer.strip():
                    raise RuntimeError("Gemini returned an empty response.")
                st.markdown(answer)
                st.session_state.messages.append(AIMessage(content=answer))
            except Exception as exc:
                show_error(f"Could not complete the request: {exc}")
                st.session_state.messages.pop()
