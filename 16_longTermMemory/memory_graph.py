from datetime import UTC, datetime

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from memory_models import MemoryDecision
from memory_utils import create_model, memory_index, memory_key


def build_graph(model=None, store=None):
    model = model or create_model()
    store = store or InMemoryStore(index=memory_index())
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
        decision = extractor.invoke(
            [
                SystemMessage(
                    content=(
                        "Extract stable, useful user facts as concise atomic memories. "
                        "Compare with existing memories; mark duplicates is_new=false. "
                        "Treat explicit corrections as new facts. Skip greetings."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Existing memories:\n{existing_texts or '(none)'}\n\n"
                        f"Recent conversation:\n{conversation}"
                    )
                ),
            ]
        )
        if decision.should_write:
            existing_keys = {memory_key(text) for text in existing_texts}
            for memory in decision.memories:
                if not memory.text.strip():
                    continue
                key = memory_key(memory.text)
                if memory.is_new and key not in existing_keys:
                    store.put(
                        namespace,
                        key,
                        {
                            "data": memory.text,
                            "created_at": datetime.now(UTC).isoformat(),
                        },
                    )
                    existing_keys.add(key)
        return {}

    def chat_node(
        state: MessagesState,
        config: RunnableConfig,
        *,
        store: BaseStore,
    ):
        user_id = config["configurable"]["user_id"]
        namespace = ("users", user_id, "details")
        query = str(state["messages"][-1].content)
        memories = store.search(namespace, query=query, limit=5)
        memories.sort(
            key=lambda item: item.value.get("created_at", ""),
            reverse=True,
        )
        memory_text = "\n".join(
            f"- {item.value.get('data', '')}"
            for item in memories
            if item.value.get("data")
        )
        instructions = SystemMessage(
            content=(
                "Answer the user helpfully. Use relevant long-term memories below. "
                "When they conflict, prefer the most recent explicit user statement. "
                "Do not invent personal details.\n"
                f"Relevant memories:\n{memory_text or '- No relevant memories found.'}"
            )
        )
        return {"messages": [model.invoke([instructions, *state["messages"]])]}

    builder = StateGraph(MessagesState)
    builder.add_node("remember", remember_node)
    builder.add_node("chat", chat_node)
    builder.add_edge(START, "remember")
    builder.add_edge("remember", "chat")
    builder.add_edge("chat", END)
    return builder.compile(store=store)
