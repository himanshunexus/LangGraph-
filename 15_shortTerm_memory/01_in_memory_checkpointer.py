from langchain_core.messages import SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph

from common import create_model


def build_graph(model=None, checkpointer=None):
    model = model or create_model()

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
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


def main():
    graph = build_graph()
    # The same thread_id restores its messages; another ID starts a clean thread.
    thread_1 = {"configurable": {"thread_id": "thread-1"}}
    thread_2 = {"configurable": {"thread_id": "thread-2"}}

    first = graph.invoke(
        {"messages": [("human", "Hi, my name is Mahi.")]},
        config=thread_1,
    )
    print("thread-1:", first["messages"][-1].content)

    second = graph.invoke(
        {"messages": [("human", "What is my name?")]},
        config=thread_1,
    )
    print("thread-1:", second["messages"][-1].content)

    isolated = graph.invoke(
        {"messages": [("human", "What is my name?")]},
        config=thread_2,
    )
    print("thread-2:", isolated["messages"][-1].content)


if __name__ == "__main__":
    main()
