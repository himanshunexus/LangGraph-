# Notes: Isolated-State and Shared-State Subgraphs

This chapter builds the same English-answer-to-Hindi workflow in two graph
compositions. The first creates a state boundary and maps values explicitly.
The second reuses the parent state schema and mounts the subgraph directly.

## Workflow

```mermaid
flowchart LR
    Q[Question] --> ANSWER[Gemini: answer in English]
    ANSWER --> EN[English answer]
    EN --> ISO{Subgraph state pattern}
    ISO -->|isolated: input_text| CHILD1[translate_text]
    CHILD1 -->|translated_text mapped to hindi_answer| OUT1[Parent result]
    ISO -->|shared: SharedState| CHILD2[translate_text]
    CHILD2 --> OUT2[Parent result]
```

## 1. Isolated-state subgraph

The translation child has a small private contract:

```python
class SubState(TypedDict):
    input_text: str
    translated_text: str
```

The parent uses different field names:

```python
class ParentState(TypedDict):
    question: str
    english_answer: str
    hindi_answer: str
```

The parent wrapper explicitly adapts those contracts:

```python
result = subgraph.invoke(
    {"input_text": parent_state["english_answer"]},
    config=config,
)
return {"hindi_answer": result["translated_text"]}
```

This pattern is useful when a child graph should remain reusable and unaware of
the parent's state layout. The parent result contains only its declared keys;
`input_text` and `translated_text` are not copied into `ParentState` unless the
wrapper explicitly maps them.

## 2. Shared-state subgraph

Both parent and child use:

```python
class SharedState(TypedDict):
    question: str
    english_answer: str
    hindi_answer: str
```

Because the state contracts match, the child can be attached directly:

```python
parent_builder.add_node("translate", subgraph_shared)
```

The child translation node reads `english_answer` and returns only
`hindi_answer`. LangGraph merges that update into the shared parent state. This
is concise when the child naturally works with the same fields, but it couples
the child to that shared schema.

## Checkpoint persistence

Both builders compile the parent with an `InMemorySaver` by default and accept
a different checkpointer when one is supplied. Invoke a graph with a stable
thread ID to retain its state between calls:

```python
config = {"configurable": {"thread_id": "translation-42"}}
result = graph.invoke({"question": "Why do trees matter?"}, config=config)
snapshot = graph.get_state(config)
```

The in-memory saver is process-local and is intended for this runnable
example. Use a durable checkpointer for state that must survive restarts.
The isolated child is invoked with the parent's `RunnableConfig`, keeping the
same execution context. Parent outputs still expose only the keys declared by
`ParentState`; child state is not implicitly merged into that state.

## Streaming and inspecting subgraph state

The parent can stream completed nodes:

```python
for update in graph.stream(
    {"question": "Why do trees matter?"},
    config=config,
    stream_mode="updates",
):
    print(update)
```

To include events from either nested subgraph, use `subgraphs=True` and inspect
the returned namespace with each update:

```python
for namespace, update in graph.stream(
    {"question": "Why do trees matter?"},
    config=config,
    stream_mode="updates",
    subgraphs=True,
):
    print(namespace, update)
```

Both patterns emit a namespaced `translate_text` update when subgraph
streaming is enabled. The isolated child update uses `SubState` keys, while
the parent update contains only `hindi_answer` because that is what the
wrapper mapped back. In the shared-state pattern the child uses the same
state keys as its parent.

`graph.get_state(config)` shows the parent checkpoint, not the isolated
child's private keys. A completed child checkpoint is stored under its nested
checkpoint namespace; inspect the child's updates while streaming, or inspect
namespaced entries from the checkpointer. `graph.get_state(config,
subgraphs=True)` is useful when a nested graph has a pending task or
interruption and its child snapshot is available.

## Files

| File | Responsibility |
| --- | --- |
| `subgraphs.py` | Gemini configuration, both state schemas, both graph builders, runnable main |
| `tests/test_subgraphs.py` | Offline tests for state mapping and Gemini configuration |
| `pyproject.toml` | Dependencies managed by `uv` |
| `.env.example` | Placeholder API-key configuration |

## Run

```bash
cp .env.example .env
# Set GOOGLE_API_KEY or GEMINI_API_KEY in .env.
uv sync
uv run python subgraphs.py
```

The workspace-root `.env` is also loaded. The script makes Gemini calls;
automated tests use a fake model instead.
