from langchain_core.messages import HumanMessage, RemoveMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from common import create_model


class ChatState(MessagesState):
    summary: str = ""


def build_graph(model=None, checkpointer=None):
    model = model or create_model()

    def chat_node(state: ChatState):
        messages = list(state["messages"])
        if state.get("summary"):
            messages.insert(
                0,
                SystemMessage(
                    content=f"Conversation summary: {state['summary']}"
                ),
            )
        return {"messages": [model.invoke(messages)]}

    def should_summarize(state: ChatState) -> str:
        return "summarize" if len(state["messages"]) > 6 else END

    def summarize_node(state: ChatState):
        # Keep the newest user/assistant pair and summarize the earlier turns.
        messages_to_summarize = state["messages"][:-2]
        if not messages_to_summarize:
            return {}

        conversation = "\n".join(
            f"{message.type}: {message.content}"
            for message in messages_to_summarize
        )
        existing_summary = state.get("summary", "")
        prompt = (
            "Update the running conversation summary. Preserve useful facts, "
            "preferences, names, and unresolved requests. Keep it concise.\n\n"
            f"Existing summary:\n{existing_summary or '(none)'}\n\n"
            f"New conversation to summarize:\n{conversation}"
        )
        summary = model.invoke([HumanMessage(content=prompt)]).content
        if not isinstance(summary, str):
            summary = str(summary)

        removals = [
            RemoveMessage(id=message.id)
            for message in messages_to_summarize
        ]
        return {"summary": summary, "messages": removals}

    builder = StateGraph(ChatState)
    builder.add_node("chat", chat_node)
    builder.add_node("summarize", summarize_node)
    builder.add_edge(START, "chat")
    builder.add_conditional_edges("chat", should_summarize)
    builder.add_edge("summarize", END)
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


def main():
    graph = build_graph()
    config = {"configurable": {"thread_id": "summary-demo"}}
    prompts = [
        "My name is Mahi.",
        "I am learning LangGraph.",
        "I prefer practical examples.",
        "I use Python for my projects.",
        "I am interested in AI memory.",
        "Please keep explanations beginner-friendly.",
        "What name should you use for me?",
        "What topic am I learning?",
    ]

    for prompt in prompts:
        result = graph.invoke({"messages": [("human", prompt)]}, config=config)
        print("Assistant:", result["messages"][-1].content)
        print("Running summary:", result.get("summary", ""))
        print("Messages remaining:", len(result["messages"]))
        print("-" * 40)


if __name__ == "__main__":
    main()
