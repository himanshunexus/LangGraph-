# Notes: Short-Term Memory in LangGraph

This chapter demonstrates five ways to manage the conversation context sent to
an LLM. The scripts use Gemini `gemini-3.5-flash-lite`; a shared helper loads
the API key and creates the model.

## 1. Why LLMs need short-term memory

Most model API calls are stateless: a new request does not automatically
include earlier user and assistant messages. A chat application creates a
conversation buffer by storing messages and sending the relevant history with
each new request.

LangGraph models that buffer as graph state. A checkpointer saves that state
after graph steps, and a `thread_id` selects which conversation is restored.
Memory is therefore explicit and scoped: the application decides what gets
stored, what gets sent to the model, and how long it is retained.

## 2. Checkpointer and thread lifecycle

```mermaid
sequenceDiagram
    participant U as User
    participant G as LangGraph
    participant M as Gemini
    participant C as Checkpointer

    U->>G: Message + thread_id
    G->>C: Load thread state
    C-->>G: Prior messages
    G->>M: Conversation + new message
    M-->>G: Assistant response
    G->>C: Save updated messages
    G-->>U: Response
```

A graph call is divided into supersteps: nodes execute, state updates are
merged, and the checkpointer saves a snapshot. On the next call, the same
`thread_id` resumes that thread. A different ID starts an isolated history.

```python
config = {"configurable": {"thread_id": "thread-1"}}
result = graph.invoke({"messages": [("human", "Hello")]}, config=config)
```

## 3. Persistence options

```mermaid
flowchart LR
    APP[LangGraph application]
    APP --> RAM[InMemorySaver]
    RAM -->|current process only| MEM[(RAM)]
    APP --> PG[PostgresSaver]
    PG -->|connection| DB[(PostgreSQL 16)]
    DB --> VOL[(Docker named volume)]
```

| Saver | State lifetime | Typical use |
| --- | --- | --- |
| `InMemorySaver` | Until the Python process exits | Local experiments and tests |
| `PostgresSaver` | Across process restarts, stored in PostgreSQL | Durable multi-user services |

The PostgreSQL example starts with:

```python
with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    checkpointer.setup()
    graph = builder.compile(checkpointer=checkpointer)
```

The setup call creates the checkpointer tables if needed. The included Compose
file runs PostgreSQL 16 with a named volume. Use real credentials, TLS,
network restrictions, backups, and least-privilege roles outside local demos.

## 3.1 Context-overflow mitigation pipeline

```mermaid
flowchart TD
    HISTORY[Conversation history]
    HISTORY --> TRIM[trim_messages]
    TRIM --> REQUEST[Shorter request context<br/>Full state is retained]
    HISTORY --> DELETE[RemoveMessage]
    DELETE --> SMALLER[Smaller state<br/>Older messages are removed]
    HISTORY --> SUMMARIZE[Summarize older turns]
    SUMMARIZE --> COMPACT[Store summary + recent messages<br/>Remove summarized turns]
```

Trimming limits what the model sees for one call. Deletion changes the saved
thread state. Summarization retains a compact approximation before removing
older messages.

## 4. Five memory patterns

### 4.1 In-memory checkpointer and thread IDs

**Problem:** A single model call cannot recall previous messages; unrelated
users must not share conversation history.

**How it works:** `MessagesState` defines the message list, `InMemorySaver`
stores graph state, and `thread_id` selects the conversation. The script
introduces a name in `thread-1`, asks for it, and then asks from `thread-2`.

**Key API:**

```python
graph = builder.compile(checkpointer=InMemorySaver())
graph.invoke({"messages": [("human", "My name is Mahi.")]}, config=config)
```

**Pros:** Minimal setup; useful for local learning and tests. **Cons:** Memory
is lost on restart and is not shared across workers. **Production:** Choose a
durable checkpointer and authenticate/authorize access to every thread ID.

### 4.2 PostgreSQL persistence

**Problem:** In-memory state disappears when a process restarts.

**How it works:** `PostgresSaver` writes checkpoints to PostgreSQL. Reusing
`thread-1` after restarting the script loads its saved messages.

**Key API:** `PostgresSaver.from_conn_string(DB_URI)`,
`checkpointer.setup()`, and `builder.compile(checkpointer=checkpointer)`.

**Pros:** Durable and usable by multiple app processes. **Cons:** Requires
database operations, security, capacity planning, and cleanup. **Production:**
Use managed PostgreSQL or a highly available deployment, connection pooling,
backups, monitoring, and thread-level authorization.

### 4.3 Trimming messages

**Problem:** Sending a long conversation can exceed the model's context limit
or increase latency and token cost.

**How it works:** `trim_messages` selects a recent, structurally valid slice
before the model call. The full history remains in graph state; only the
request context is shortened.

**Key API:**

```python
trimmed_messages = trim_messages(
    state["messages"],
    max_tokens=150,
    token_counter=count_tokens_approximately,
    strategy="last",
    start_on="human",
    end_on=("human", "tool"),
)
response = model.invoke(trimmed_messages)
```

**Pros:** Fast; does not destroy saved history. **Cons:** Older details are
temporarily unavailable to the model. Approximate token counting may differ
from the provider's actual count. **Production:** Reserve context for system
instructions, tool schemas/results, and model output; prefer the provider's
token counter where available.

### 4.4 Deleting old messages

**Problem:** Even if each request is trimmed, retaining all messages makes
persisted thread state grow indefinitely.

**How it works:** After the chat node, `delete_old_messages` emits
`RemoveMessage` updates. When history exceeds ten messages, it removes all
but the most recent four from the graph state.

**Key API:**

```python
if len(state["messages"]) > 10:
    return {
        "messages": [
            RemoveMessage(id=message.id)
            for message in state["messages"][:-4]
        ]
    }
```

**Pros:** Bounded state and lower future load. **Cons:** Removed details cannot
be recalled; this is permanent for that message history. **Production:** Apply
retention policy deliberately and consider preserving audit records separately.

### 4.5 Summarization and deletion

**Problem:** Trimming and deletion lose older details that may still matter.

**How it works:** Once the message count exceeds six, the graph summarizes
everything except the latest user/assistant pair, updates the running
`summary`, removes the summarized messages, and keeps recent turns. The chat
node adds the summary as a system message on later turns.

```mermaid
flowchart LR
    START --> CHAT[chat]
    CHAT --> CHECK{should_summarize}
    CHECK -->|message count > 6| SUMMARIZE[summarize old messages]
    CHECK -->|otherwise| END
    SUMMARIZE --> DELETE[Remove summarized messages + update summary]
    DELETE --> END
```

**Key API:** `MessagesState`, a `summary` state key, conditional routing,
`RemoveMessage`, and a summarization model call.

**Pros:** Retains important older facts in a compact form. **Cons:** Adds
latency and tokens; summaries can omit or distort details. **Production:**
Keep summaries concise and factual, test important fact retention, and retain
original records separately when auditability or exact recall is required.

## 5. Trimming, deletion, and summarization

| Strategy | State size | Token cost | Information retention | Latency overhead | Best use case |
| --- | --- | --- | --- | --- | --- |
| `trim_messages` | Full stored history | Lower per request | Full state retained; old context omitted from request | Low | Keep recent context within the model window |
| `RemoveMessage` | Reduced permanently | Lower future storage and request cost | Removed details lost from thread state | Low | Enforce a strict history/retention limit |
| Summarization | Compact summary + recent turns | Summarization call adds cost; later prompts are smaller | Older details retained approximately | Medium | Long conversations where key facts should survive |

These strategies are complementary. For example, a system may summarize before
deletion, then trim the retained messages and summary to fit a request budget.

## 6. Production scaling checklist

- **Connection pooling:** Use a bounded pool or the deployment's supported
  pooling approach. Avoid creating a database connection per graph node.
- **Thread isolation:** Authorize the caller before using a `thread_id`; never
  treat an LLM-provided thread ID as an identity check. Index and query
  checkpoint data by the framework's thread identifiers.
- **Retention and TTL:** Define how long conversations and checkpoints remain.
  Clean up expired threads, summaries, and related data consistently.
- **Token budget:** Reserve space for system prompts, retrieved context, tool
  schemas/results, and completion output. Measure actual model usage and keep a
  safety margin.
- **Observability and recovery:** Track checkpoint failures, database
  capacity, latency, and retry behavior; test recovery from restarts.
- **Privacy:** Protect API keys and database credentials, encrypt connections
  and backups, and avoid storing unnecessary personal information.

## 7. Run the examples

```bash
cp .env.example .env
# Add GOOGLE_API_KEY to .env.
pip install -r requirements.txt

python 01_in_memory_checkpointer.py
python 03_trim_messages.py
python 04_delete_messages.py
python 05_summarization_workflow.py
```

For PostgreSQL, run `docker compose up -d`, then
`python 02_postgres_persistence.py`. The examples call Gemini; the automated
tests use a fake model and need neither an API key nor a running database.
