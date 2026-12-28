# Nexa AI Self-RAG System Design

## Architecture

Gemini (`langchain-google-genai`) provides direct/context generation and structured reflection. Gemini embeddings index the Nexa AI PDFs in local FAISS. Tavily is constructed only when the user enables external fallback.

```mermaid
flowchart TD
  S([Start]) --> D[decide_retrieval]
  D -->|general| GD[generate_direct] --> E([End])
  D -->|company evidence| R[retrieve] --> F[filter_relevant_docs]
  F -->|none, retries remain| Q[rewrite_query] --> R
  F -->|relevant evidence| G[generate_from_context] --> C[check_support]
  C -->|fully supported| U[check_usefulness]
  C -->|partial / no support| V{rewrite_tries >= 5?}
  V -->|no| A[revise_answer] --> C
  V -->|yes| N[no_answer_found]
  U -->|useful| E
  U -->|not useful, retries remain| Q
  U -->|not useful, cap reached| N
  N --> E
```

## Reflection loop and guarantees

`rewrite_tries` is initialized to zero. An answer revision or retrieval-query rewrite increments it. Support routing checks the cap before revision; usefulness and empty-retrieval routing check it before query rewriting. Thus neither loop can schedule work once the count is five. Empty `relevant_docs` never reaches generation with an empty context: it rewrites while budget remains, otherwise terminates.

Sharing a counter makes the total corrective work bounded and simple to explain. Separate `revision_tries` and `query_tries` would give each loop an independent budget and may improve recovery, but would need a combined graph-wide termination limit to preserve the same guarantee.

## Failure modes and trade-offs

- Missing or malformed PDFs stop ingestion with the offending path. Use `--bootstrap-docs` for generated examples.
- Gemini and Tavily calls retry `RemoteProtocolError`, `ReadError`, `ConnectError`, timeouts, and provider 429/5xx errors with bounded exponential backoff (five attempts maximum).
- FAISS indexes use local pickle metadata. Load only indexes created from trusted files.
- A relevant passage can still be insufficient. Support reflection catches unsupported claims and sends them through revision.
- Query and answer revisions add model latency and may consume the shared retry budget. Lower `k` or use concise evidence to reduce cost.
- Tavily fallback is opt-in and explicitly labels external results as not verified by Nexa AI PDFs.
