from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from memory_models import MemoryDecision, MemoryItem
from memory_utils import create_model, memory_key


def build_graph(model=None, store=None):
    model = model or create_model()
    store = store or InMemoryStore()
    extractor = model.with_structured_output(MemoryDecision)

    def remember_node(
        state: MessagesState,
        config: RunnableConfig,
        *,
        store: BaseStore,
    ):
        user_id = config["configurable"]["user_id"]
        namespace = ("users", user_id, "details")
        existing = store.search(namespace, limit=100)
        existing_texts = [
            item.value.get("data", "")
            for item in existing
            if item.value.get("data")
        ]
        conversation = "\n".join(
            f"{message.type}: {message.content}"
            for message in state["messages"][-6:]
        )
        prompt = (
            "Extract useful, stable user facts from the conversation as short, "
            "atomic memories. Compare them with existing memories. Mark exact or "
            "equivalent facts is_new=false. Treat a clear correction or changed "
            "preference as a new fact. Do not save greetings or temporary details.\n\n"
            f"Existing memories:\n{existing_texts or '(none)'}\n\n"
            f"Recent conversation:\n{conversation}"
        )
        decision = extractor.invoke(
            [
                SystemMessage(content="Extract and deduplicate user memories."),
                HumanMessage(content=prompt),
            ]
        )
        if not decision.should_write:
            print("No useful new memories to save.")
            return {}

        existing_keys = {memory_key(text) for text in existing_texts}
        written = 0
        for memory in decision.memories:
            if not memory.text.strip():
                continue
            key = memory_key(memory.text)
            if not memory.is_new or key in existing_keys:
                continue
            store.put(namespace, key, {"data": memory.text})
            existing_keys.add(key)
            written += 1

        print(f"New memories saved: {written}")
        return {}

    builder = StateGraph(MessagesState)
    builder.add_node("remember", remember_node)
    builder.add_edge(START, "remember")
    builder.add_edge("remember", END)
    return builder.compile(store=store)


def main():
    store = InMemoryStore()
    graph = build_graph(store=store)
    config = {"configurable": {"thread_id": "memory-demo", "user_id": "u1"}}

    for message in (
        "Please remember that I prefer concise Python examples.",
        "Please remember that I prefer concise Python examples.",
        "I am currently learning LangGraph.",
    ):
        graph.invoke({"messages": [("human", message)]}, config=config)
        print("Stored memories:")
        for item in store.search(("users", "u1", "details"), limit=20):
            print(f"- {item.value['data']}")


if __name__ == "__main__":
    main()
