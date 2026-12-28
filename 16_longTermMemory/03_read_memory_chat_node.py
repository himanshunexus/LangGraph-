from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from memory_utils import create_model


def build_graph(model=None, store=None):
    model = model or create_model()
    store = store or InMemoryStore()

    def chat_node(
        state: MessagesState,
        config: RunnableConfig,
        *,
        store: BaseStore,
    ):
        user_id = config["configurable"]["user_id"]
        namespace = ("users", user_id, "details")
        memories = store.search(namespace, limit=20)
        memory_text = "\n".join(
            f"- {item.value.get('data', '')}"
            for item in memories
            if item.value.get("data")
        )
        instructions = SystemMessage(
            content=(
                "Answer helpfully. Use these long-term user memories when relevant. "
                "If two memories conflict, prefer the most recently saved one. "
                "Do not invent personal facts.\n"
                f"Long-term memories:\n{memory_text or '- No saved memories.'}"
            )
        )
        return {"messages": [model.invoke([instructions, *state["messages"]])]}

    builder = StateGraph(MessagesState)
    builder.add_node("chat", chat_node)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)
    return builder.compile(store=store)


def main():
    store = InMemoryStore()
    store.put(
        ("users", "u1", "details"),
        "learning",
        {"data": "The user is learning LangGraph and prefers beginner examples."},
    )
    graph = build_graph(store=store)

    for thread_id, question in (
        ("thread-1", "What am I learning?"),
        ("thread-2", "Please explain it in my preferred style."),
    ):
        result = graph.invoke(
            {"messages": [("human", question)]},
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "user_id": "u1",
                }
            },
        )
        print(f"{thread_id}: {result['messages'][-1].content}")


if __name__ == "__main__":
    main()
