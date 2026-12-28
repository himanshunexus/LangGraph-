from langchain_core.messages import SystemMessage
from langgraph.graph import START, MessagesState, StateGraph

from common import create_model


DB_URI = "postgresql://postgres:postgres@localhost:5432/postgres"


def build_graph(model, checkpointer):
    def chat_node(state: MessagesState):
        instructions = SystemMessage(
            content=(
                "Answer using only this conversation. If a requested personal "
                "detail is not in this conversation, say you do not know it."
            )
        )
        return {"messages": [model.invoke([instructions, *state["messages"]])]}

    builder = StateGraph(MessagesState)
    builder.add_node("chat", chat_node)
    builder.add_edge(START, "chat")
    return builder.compile(checkpointer=checkpointer)


def main():
    try:
        from langgraph.checkpoint.postgres import PostgresSaver
    except ImportError as exc:
        raise SystemExit(
            "PostgreSQL checkpointer is not installed in this Python environment. "
            "From 15_shortTerm_memory, run: "
            "python -m pip install -r requirements.txt"
        ) from exc

    # Start PostgreSQL with `docker compose up -d`; rerun this script to verify
    # the same thread's messages remain available after a process restart.
    with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
        checkpointer.setup()
        graph = build_graph(create_model(), checkpointer)
        config = {"configurable": {"thread_id": "thread-1"}}

        # Introduce the user only once so rerunning this script tests persistence.
        if checkpointer.get_tuple(config) is None:
            first = graph.invoke(
                {"messages": [("human", "Hi, my name is Mahi.")]},
                config=config,
            )
            print("Assistant:", first["messages"][-1].content)

        second = graph.invoke(
            {"messages": [("human", "give me a list of your capabilities?")]},
            config=config,
        )
        print("Assistant:", second["messages"][-1].content)
        print("Messages saved in this thread:", len(second["messages"]))


if __name__ == "__main__":
    main()
