import importlib
import sys
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.store.memory import InMemoryStore

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class FakeEmbeddings(Embeddings):
    def _vector(self, text):
        normalized = text.casefold()
        return [
            float("learn" in normalized),
            float("prefer" in normalized or "short" in normalized),
            float("python" in normalized),
            1.0,
        ]

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)


class FakeExtractor:
    def __init__(self, decisions):
        self.decisions = iter(decisions)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return next(self.decisions)


class FakeModel:
    def __init__(self, decisions=()):
        self.extractor = FakeExtractor(decisions)
        self.chat_calls = []

    def with_structured_output(self, schema):
        return self.extractor

    def invoke(self, messages):
        self.chat_calls.append(list(messages))
        return AIMessage(content="Offline answer")


def test_basic_store_crud_is_scoped_by_user_namespace():
    demo = importlib.import_module("01_memory_store_basics")
    store = InMemoryStore()
    user_namespace = ("users", "u1")
    store.put(user_namespace, "profile", {"name": "Mahi"})

    assert store.get(user_namespace, "profile").value["name"] == "Mahi"
    assert len(store.search(user_namespace)) == 1
    assert store.search(("users", "u2")) == []
    assert callable(demo.main)


def test_semantic_store_finds_relevant_fact():
    demo = importlib.import_module("02_semantic_search_store")
    store = demo.build_store(FakeEmbeddings())

    results = store.search(
        ("users", "u1"),
        query="What is the user currently learning?",
        limit=1,
    )

    assert "learning Python and LangGraph" in results[0].value["data"]


def test_read_memory_chat_uses_same_user_memory_across_threads():
    demo = importlib.import_module("03_read_memory_chat_node")
    store = InMemoryStore()
    store.put(
        ("users", "u1", "details"),
        "preference",
        {"data": "The user prefers concise explanations."},
    )
    model = FakeModel()
    graph = demo.build_graph(model=model, store=store)

    for thread_id in ("thread-1", "thread-2"):
        graph.invoke(
            {"messages": [HumanMessage(content="How should you explain things?")]},
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "user_id": "u1",
                }
            },
        )

    prompts = [call[0].content for call in model.chat_calls]
    assert all("prefers concise explanations" in prompt for prompt in prompts)


def test_extraction_skips_exact_duplicate_and_writes_new_fact():
    demo = importlib.import_module("04_extract_dedup_memories")
    from memory_models import MemoryDecision, MemoryItem

    existing_fact = MemoryItem(
        text="The user prefers concise answers.",
        is_new=True,
    )
    new_fact = MemoryItem(text="The user is learning LangGraph.", is_new=True)
    model = FakeModel(
        [
            MemoryDecision(
                should_write=True,
                memories=[existing_fact, new_fact],
            ),
            MemoryDecision(
                should_write=True,
                memories=[
                    MemoryItem(
                        text="The user prefers concise answers.",
                        is_new=False,
                    )
                ],
            ),
        ]
    )
    store = InMemoryStore()
    store.put(
        ("users", "u1", "details"),
        demo.memory_key(existing_fact.text),
        {"data": existing_fact.text},
    )
    graph = demo.build_graph(model=model, store=store)
    config = {"configurable": {"thread_id": "memory-test", "user_id": "u1"}}

    for message in ("I am learning LangGraph.", "I still prefer concise answers."):
        graph.invoke({"messages": [HumanMessage(content=message)]}, config=config)

    memories = store.search(("users", "u1", "details"), limit=10)
    assert len(memories) == 2
    assert {item.value["data"] for item in memories} == {
        existing_fact.text,
        new_fact.text,
    }


def test_merged_graph_recalls_user_facts_across_threads():
    from memory_graph import build_graph
    from memory_utils import memory_index
    from memory_models import MemoryDecision, MemoryItem

    model = FakeModel(
        [
            MemoryDecision(
                should_write=True,
                memories=[
                    MemoryItem(text="The user is learning LangGraph.", is_new=True)
                ],
            ),
            MemoryDecision(should_write=False, memories=[]),
        ]
    )
    store = InMemoryStore(index=memory_index(FakeEmbeddings()))
    graph = build_graph(model=model, store=store)
    graph.invoke(
        {"messages": [HumanMessage(content="I am learning LangGraph.")]},
        config={
            "configurable": {
                "thread_id": "thread-1",
                "user_id": "u1",
            }
        },
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="What am I learning?")]},
        config={
            "configurable": {
                "thread_id": "thread-2",
                "user_id": "u1",
            }
        },
    )

    chat_prompt = model.chat_calls[-1][0]
    assert isinstance(chat_prompt, SystemMessage)
    assert "learning LangGraph" in chat_prompt.content
    assert result["messages"][-1].content == "Offline answer"
