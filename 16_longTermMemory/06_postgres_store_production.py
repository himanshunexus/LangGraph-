from memory_utils import create_embeddings, memory_index
from memory_graph import build_graph


DB_URI = "postgresql://postgres:postgres@localhost:5432/postgres"


def main():
    try:
        from langgraph.store.postgres import PostgresStore
    except ImportError as exc:
        raise SystemExit(
            "PostgreSQL store is not installed in this Python environment. "
            "From 16_longTermMemory, run: "
            "python -m pip install -r requirements.txt"
        ) from exc

    # Start PostgreSQL with `docker compose up -d`; reuse the same user namespace
    # after restarting this script to verify that long-term memories persist.
    index = memory_index(create_embeddings())
    with PostgresStore.from_conn_string(DB_URI, index=index) as store:
        # setup creates the store tables and the vector index configured above.
        store.setup()
        graph = build_graph(store=store)
        turns = (
            ("thread-1", "Remember that I enjoy learning Python."),
            ("thread-1", "I prefer concise answers."),
            ("thread-2", "What do I enjoy learning, and how should you answer?"),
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
