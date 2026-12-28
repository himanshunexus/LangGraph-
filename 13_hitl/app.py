from __future__ import annotations

import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from hitl import (
    DEFAULT_MODEL,
    build_question_approval_graph,
    build_stock_approval_graph,
)


st.set_page_config(
    page_title="Human-in-the-Loop | LangGraph",
    page_icon="🧑‍⚖️",
    layout="wide",
)

st.title("Human-in-the-Loop with LangGraph")
st.caption(
    "Review a question before Gemini answers, or approve a simulated stock tool action."
)


@st.cache_resource
def question_graph():
    return build_question_approval_graph()


@st.cache_resource
def stock_graph():
    return build_stock_approval_graph()


def thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def message_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return str(content)


def pending_interrupt(result: dict) -> dict | None:
    interruptions = result.get("__interrupt__", ())
    if not interruptions:
        return None
    value = interruptions[0].value
    return value if isinstance(value, dict) else {"message": str(value)}


for key, default in (
    ("question_pending", None),
    ("question_result", None),
    ("question_thread_id", None),
    ("stock_pending", None),
    ("stock_thread_id", uuid.uuid4().hex),
    ("stock_messages", []),
):
    if key not in st.session_state:
        st.session_state[key] = default


question_tab, stock_tab = st.tabs(
    ["Approve before answering", "Approve a tool action"]
)

with question_tab:
    st.subheader("Example 1: Question approval")
    st.write(
        "LangGraph pauses before Gemini answers. Approve to continue, or reject "
        "to finish without calling the model."
    )
    with st.form("question_form"):
        question = st.text_area(
            "Question for Gemini",
            placeholder="Explain gradient descent in simple terms.",
            disabled=st.session_state.question_pending is not None,
        )
        submit_question = st.form_submit_button(
            "Submit for review",
            type="primary",
            disabled=st.session_state.question_pending is not None,
        )

    if submit_question:
        if not question.strip():
            st.error("Enter a question before submitting it.")
        else:
            try:
                st.session_state.question_thread_id = uuid.uuid4().hex
                result = question_graph().invoke(
                    {"messages": [HumanMessage(content=question.strip())]},
                    config=thread_config(st.session_state.question_thread_id),
                )
                st.session_state.question_pending = pending_interrupt(result)
                st.session_state.question_result = None
            except Exception as exc:
                st.error(f"Could not start the approval flow: {exc}")

    pending_question = st.session_state.question_pending
    if pending_question:
        st.warning(pending_question.get("reason", "Review this request."))
        st.markdown("**Question**")
        st.write(pending_question.get("question", ""))
        approve_col, reject_col = st.columns(2)

        if approve_col.button("Approve and answer", type="primary"):
            try:
                result = question_graph().invoke(
                    Command(resume={"approved": True}),
                    config=thread_config(st.session_state.question_thread_id),
                )
                st.session_state.question_result = message_text(
                    result["messages"][-1].content
                )
                st.session_state.question_pending = None
                st.rerun()
            except Exception as exc:
                st.error(f"Could not resume the approved request: {exc}")

        if reject_col.button("Reject question"):
            try:
                result = question_graph().invoke(
                    Command(resume={"approved": False}),
                    config=thread_config(st.session_state.question_thread_id),
                )
                st.session_state.question_result = message_text(
                    result["messages"][-1].content
                )
                st.session_state.question_pending = None
                st.rerun()
            except Exception as exc:
                st.error(f"Could not resume the rejected request: {exc}")

    if st.session_state.question_result:
        st.markdown("**Result**")
        st.write(st.session_state.question_result)

with stock_tab:
    st.subheader("Example 2: Tool approval")
    st.warning(
        "This is an approval-flow demonstration only. It never connects to a broker "
        "or places a real stock order."
    )

    if st.button("New stock demo chat"):
        st.session_state.stock_thread_id = uuid.uuid4().hex
        st.session_state.stock_messages = []
        st.session_state.stock_pending = None
        st.rerun()

    for role, content in st.session_state.stock_messages:
        with st.chat_message(role):
            st.write(content)

    pending_stock = st.session_state.stock_pending
    if pending_stock:
        st.warning(pending_stock.get("message", "Review this tool action."))
        st.json(
            {
                "symbol": pending_stock.get("symbol"),
                "quantity": pending_stock.get("quantity"),
                "action": pending_stock.get("action"),
            }
        )
        approve_col, reject_col = st.columns(2)
        stock_config = thread_config(st.session_state.stock_thread_id)

        def resume_stock(approved: bool) -> None:
            result = stock_graph().invoke(
                Command(resume={"approved": approved}),
                config=stock_config,
            )
            next_pending = pending_interrupt(result)
            st.session_state.stock_pending = next_pending
            if next_pending is None:
                st.session_state.stock_messages.append(
                    ("assistant", message_text(result["messages"][-1].content))
                )
            st.rerun()

        if approve_col.button("Approve demo action", type="primary"):
            try:
                resume_stock(True)
            except Exception as exc:
                st.error(f"Could not resume the approved tool action: {exc}")
        if reject_col.button("Reject demo action"):
            try:
                resume_stock(False)
            except Exception as exc:
                st.error(f"Could not resume the rejected tool action: {exc}")

    prompt = st.chat_input(
        "Ask to stage a simulated purchase, e.g. buy 5 shares of AAPL",
        disabled=st.session_state.stock_pending is not None,
        key="stock_chat_input",
    )
    if prompt:
        st.session_state.stock_messages.append(("user", prompt))
        try:
            result = stock_graph().invoke(
                {"messages": [HumanMessage(content=prompt)]},
                config=thread_config(st.session_state.stock_thread_id),
            )
            st.session_state.stock_pending = pending_interrupt(result)
            if st.session_state.stock_pending is None:
                st.session_state.stock_messages.append(
                    ("assistant", message_text(result["messages"][-1].content))
                )
            st.rerun()
        except Exception as exc:
            st.session_state.stock_messages.pop()
            st.error(f"Could not process this message: {exc}")

st.sidebar.header("Setup")
st.sidebar.code(f"Model: {DEFAULT_MODEL}")
st.sidebar.caption(
    "Set GEMINI_API_KEY in 13_hitl/.env or the workspace-root .env. "
    "The workspace key takes precedence."
)
st.sidebar.markdown(
    """
    **In this chapter**

    - Reliability, accountability, and human oversight
    - Approve/reject before a model response
    - Pause/resume a tool call with a checkpointer
    - Keep a simulated action from becoming a real trade
    """
)
