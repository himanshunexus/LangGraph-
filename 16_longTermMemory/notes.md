# Notes: Long-Term Memory in LangGraph

This chapter shows how an application can retain user facts across separate
conversation threads. Chat turns stay in graph state; durable user memories
live in a `BaseStore` namespace keyed by user identity.

## 1. Short-term vs. long-term memory

| Concern | Short-term conversation memory | Long-term user memory |
| --- | --- | --- |
| LangGraph API | Checkpointer | `BaseStore` |
| Key | `thread_id` | Namespace, such as `("users", user_id, "details")` |
| Scope | One conversation | User profile shared across threads |
| Typical data | Recent messages and tool results | Preferences, stable facts, learned interests |
| Example storage | `InMemorySaver`, `PostgresSaver` | `InMemoryStore`, `PostgresStore` |

A checkpointer restores messages for one thread. A store is addressed
separately and can be shared by many threads that use the same authorized
user namespace. A `thread_id` is not an identity or access-control mechanism.

## 2. Namespace hierarchy and cross-thread access

```mermaid
flowchart TD
    STORE[BaseStore]
    STORE --> USERS[users]
    USERS --> U1[user_id: u1]
    USERS --> U2[user_id: u2]
    U1 --> DETAILS[details namespace]
    U1 --> PREFS[preferences namespace]
    DETAILS --> T1[thread-1 reads/writes]
    DETAILS --> T2[thread-2 reads/writes]
    U2 --> OTHER[isolated user memories]
```

The namespace `("users", user_id, "details")` is independent of the thread.
Always take `user_id` from trusted authenticated application context, not
from free-form model output.

## 3. Merged remember/chat workflow

```mermaid
flowchart LR
    START --> REMEMBER[remember node]
    REMEMBER -->|read existing facts| STORE[(BaseStore)]
    STORE -->|write new atomic facts| REMEMBER
    REMEMBER --> CHAT[chat node]
    CHAT -->|semantic search for relevant facts| STORE
    STORE -->|personalized context| CHAT
    CHAT --> END
```

The `remember` node compares recent messages with existing user memories,
extracts atomic facts, deduplicates them, and writes only new items. The
`chat` node retrieves relevant items and adds them to its system prompt. Both
nodes receive `store` from `builder.compile(store=store)` and get `user_id`
from `RunnableConfig`.

## 4. In-memory vs PostgreSQL store

```mermaid
flowchart LR
    APP[LangGraph application]
    APP --> RAM[InMemoryStore]
    RAM --> PROCESS[(Process RAM)]
    APP --> PGSTORE[PostgresStore]
    PGSTORE --> PG[(PostgreSQL 16 + pgvector)]
    PG --> VOLUME[(Docker named volume)]
    PGSTORE --> EMBED[Gemini embedding model]
    EMBED --> PG
```

| Store | Persistence | Best fit |
| --- | --- | --- |
| `InMemoryStore` | Process memory only | Tutorials, tests, prototypes |
| `PostgresStore` | Database and persistent volume | Durable multi-process applications |

The production example supplies an index configuration to
`PostgresStore.from_conn_string(...)`, then calls `store.setup()` to create
the tables and vector index. The Compose image includes pgvector because
PostgreSQL's standard image does not include the vector extension.

## 5. Six concepts

### 5.1 `InMemoryStore`, namespaces, and CRUD

**Problem:** A user profile should be retrievable even when a new conversation
starts.

**How it works:** `put` writes a JSON-like value under a tuple namespace and
key; `get` reads that key; `search` lists records in the namespace.

```python
namespace = ("users", "u1")
store.put(namespace, "profile", {"name": "Mahi"})
profile = store.get(namespace, "profile")
memories = store.search(namespace, limit=10)
```

**Trade-offs:** Easy to understand and fast, but process-local and not
shared across workers. **Production:** Persist the store and validate the
authenticated user before constructing the namespace.

### 5.2 Semantic search with embeddings

**Problem:** Exact keyword lookups miss semantically relevant facts phrased
with different words.

**How it works:** Each memory's `data` field and the query are embedded; the
store returns nearby vectors. This example uses Gemini
`gemini-embedding-001` with `output_dimensionality=768` and configures
`dims=768`.

```python
store = InMemoryStore(
    index={
        "embed": embeddings,
        "dims": 768,
        "fields": ["data"],
    }
)
matches = store.search(
    ("users", "u1"),
    query="What is the user currently learning?",
    limit=1,
)
```

**Trade-offs:** Finds paraphrases but costs embedding calls and index memory;
similarity is not proof of truth. **Production:** Keep the embedding model,
dimensions, and vector index compatible during upgrades.

### 5.3 Reading memories in a chat node

**Problem:** The current thread may not contain user facts saved in another
thread.

**How it works:** The node reads `user_id` from config, searches that user's
details namespace, formats the results, and adds them to the Gemini system
prompt.

```python
def chat_node(state, config, *, store: BaseStore):
    user_id = config["configurable"]["user_id"]
    memories = store.search(("users", user_id, "details"), limit=20)
    ...
```

Compile with `builder.compile(store=store)`. Use different `thread_id` values
and the same authorized `user_id` to share long-term facts without sharing
short-term message history.

**Trade-offs:** Simple retrieval may return too many or irrelevant items.
**Production:** Use semantic retrieval, access checks, relevance thresholds,
and a strict prompt context budget.

### 5.4 Extracting and deduplicating memories

**Problem:** Saving every message creates noisy, repeated, and overly
temporary personal data.

**How it works:** Pydantic `MemoryDecision` structured output asks Gemini to
extract concise `MemoryItem` facts, compare against existing records, and mark
whether each item is new. Exact normalized facts use stable hash keys, so
repeated writes cannot create duplicate keys.

```python
decision = model.with_structured_output(MemoryDecision).invoke(messages)
if decision.should_write and memory.is_new:
    store.put(namespace, memory_key(memory.text), {"data": memory.text})
```

**Trade-offs:** Extraction adds model latency and can make mistakes; exact
hashing catches exact duplicates but not every paraphrase. **Production:**
Combine model-assisted comparison with deterministic keys, user review for
sensitive data, and an explicit correction/deletion policy.

### 5.5 Merged `remember -> chat` graph

**Problem:** Separate extraction and chat scripts do not show how to
personalize every turn.

**How it works:** The graph executes `remember` before `chat`. The first node
reads/writes the user store; the second searches for relevant facts and
generates the answer. `thread-2` can use facts collected on `thread-1`.

```python
builder.add_edge(START, "remember")
builder.add_edge("remember", "chat")
builder.add_edge("chat", END)
graph = builder.compile(store=store)
```

**Trade-offs:** Two model calls per turn may add cost and latency.
**Production:** Run extraction asynchronously or in a background job if
blocking chat responses is too slow.

### 5.6 Persistent `PostgresStore`

**Problem:** In-memory memories disappear when the process exits and are not
shared between application instances.

**How it works:** `PostgresStore` saves namespaced items and, when configured,
their vectors in PostgreSQL/pgvector. `store.setup()` initializes the schema
and index.

```python
with PostgresStore.from_conn_string(DB_URI, index=index) as store:
    store.setup()
    graph = build_graph(store=store)
```

**Trade-offs:** Durable and shareable, but introduces database and vector
operations. **Production:** Use pooling, backups, TLS, least-privilege
credentials, monitoring, and schema/index migrations.

## 6. Deduplication, retrieval, and contradictions

- **Exact-key `put`:** This project hashes normalized fact text into a stable
  key. Re-inserting an exact same fact targets the same key instead of
  duplicating it.
- **Semantic retrieval:** `search(namespace, query=..., limit=...)` retrieves
  relevant facts by vector similarity. It is not a substitute for exact
  identity checks or authorization.
- **Atomic facts:** Store one user fact per item (for example, “Prefers short
  Python examples”), not an entire chat transcript. Smaller facts are easier
  to retrieve and deduplicate.
- **Paraphrased duplicates:** The extraction model compares existing facts
  and can mark semantic repeats `is_new=false`; test this behavior and keep
  deterministic exact-key protection as a second guard.
- **Contradictions/updates:** This beginner schema stores a corrected
  statement as a newer fact and prompts the chat node to prefer the latest
  explicit statement. For production, extract a stable subject/key (such as
  `answer_style`), update that item in place, retain an audit/version trail if
  needed, and provide a user correction/deletion mechanism.
- **Uncertain facts:** Do not persist sensitive or low-confidence statements
  without an explicit product policy and user consent.

## 7. Production scaling checklist

- **Connection pooling:** Use a bounded PostgreSQL connection pool and reuse
  store connections instead of opening one for each graph node.
- **Vector sizing:** Match `dims` to the embedding output dimension. Estimate
  index size, query latency, and re-embedding/migration cost before scaling.
- **Tenant isolation:** Derive namespace components from authenticated identity;
  never trust a model- or user-controlled `user_id` for authorization.
- **PII and retention:** Minimize stored personal data, define TTL/deletion
  rules, and protect logs, backups, and database access.
- **Write latency:** Extraction can be asynchronous/background work. Decide
  whether a turn waits for memory extraction or accepts eventual consistency.
- **Memory quality:** Deduplicate paraphrases, resolve updates, track source
  and timestamps, and give users a way to inspect and correct stored memories.
- **Context budget:** Retrieve only a few relevant facts, filter low-score
  matches, and reserve room for system prompts, conversation messages, and
  Gemini's completion.

## 8. Run and test

```bash
cp .env.example .env
# Set GOOGLE_API_KEY in .env.
python -m pip install -r requirements.txt
python 01_memory_store_basics.py
python 02_semantic_search_store.py
python 03_read_memory_chat_node.py
python 04_extract_dedup_memories.py
python 05_merged_remember_chat_graph.py
```

For PostgreSQL, run `docker compose up -d`, then
`python 06_postgres_store_production.py`. Tests use fake models and embeddings,
so `pytest` does not need an API key or a running database.
