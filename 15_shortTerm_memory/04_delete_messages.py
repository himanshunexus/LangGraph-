from langchain_core.messages import RemoveMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from common import create_model


def build_graph(model=None, checkpointer=None):
    model = model or create_model()

    def chat_node(state: MessagesState):
        return {"messages": [model.invoke(state["messages"])]}

    def delete_old_messages(state: MessagesState):
        messages = state["messages"]
        before = len(messages)
        if before <= 10:
            print(f"Messages before cleanup: {before}; after cleanup: {before}")
            return {"messages": []}

        # RemoveMessage is a permanent graph-state update, not request-only trimming.
        removals = [RemoveMessage(id=message.id) for message in messages[:-4]]
        print(
            f"Messages before cleanup: {before}; "
            f"messages removed: {len(removals)}; remaining: 4"
        )
        return {"messages": removals}

    builder = StateGraph(MessagesState)
    builder.add_node("chat", chat_node)
    builder.add_node("delete_old_messages", delete_old_messages)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", "delete_old_messages")
    builder.add_edge("delete_old_messages", END)
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


def main():
    graph = build_graph()
    config = {"configurable": {"thread_id": "delete-demo"}}
    prompts = [
        "My favorite color is teal.",
        "I enjoy hiking.",
        "I live near a large park.",
        "I prefer short answers.",
        "I drink coffee in the morning.",
        "What is my favorite color?",
    ]

    for prompt in prompts:
        result = graph.invoke({"messages": [("human", prompt)]}, config=config)
        print(
            f"Turn complete. Messages remaining in state: "
            f"{len(result['messages'])}"
        )


if __name__ == "__main__":
    main()
