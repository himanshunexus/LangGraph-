from langchain_core.messages.utils import (
    count_tokens_approximately,
    trim_messages,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph

from common import create_model


MAX_TOKENS = 150


def build_graph(model=None, checkpointer=None):
    model = model or create_model()

    def chat_node(state: MessagesState):
        # Trim only this model request; the checkpointer keeps full state history.
        trimmed_messages = trim_messages(
            state["messages"],
            max_tokens=MAX_TOKENS,
            token_counter=count_tokens_approximately,
            strategy="last",
            start_on="human",
            end_on=("human", "tool"),
        )
        print(
            f"Messages in state: {len(state['messages'])}; "
            f"messages sent to Gemini: {len(trimmed_messages)}"
        )
        return {"messages": [model.invoke(trimmed_messages)]}

    builder = StateGraph(MessagesState)
    builder.add_node("chat", chat_node)
    builder.add_edge(START, "chat")
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


def main():
    graph = build_graph()
    config = {"configurable": {"thread_id": "trim-demo"}}
    prompts = [
        "Remember this detail: my favorite color is teal. " + "The sky is blue. " * 30,
        "What is my favorite color? " + "Please answer briefly. " * 30,
        "What detail did I ask you to remember? " + "Keep the answer concise. " * 30,
    ]

    for prompt in prompts:
        result = graph.invoke({"messages": [("human", prompt)]}, config=config)
        print("Assistant:", result["messages"][-1].content)
        print("Full messages retained in state:", len(result["messages"]))


if __name__ == "__main__":
    main()
