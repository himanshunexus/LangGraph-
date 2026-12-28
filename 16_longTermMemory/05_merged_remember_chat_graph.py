from langgraph.store.memory import InMemoryStore

from memory_graph import build_graph
from memory_utils import memory_index


def main():
    store = InMemoryStore(index=memory_index())
    graph = build_graph(store=store)
    turns = (
        ("thread-1", "Remember that I prefer short Python examples."),
        ("thread-1", "I am currently learning LangGraph."),
        ("thread-2", "What am I learning, and how should you explain it?"),
    )

    for thread_id, message in turns:
        result = graph.invoke(
            {"messages": [("human", message)]},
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
