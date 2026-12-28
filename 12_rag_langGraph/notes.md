# Notes: PDF RAG with LangGraph

This chapter adds document question-answering to a Gemini chatbot. It uses
retrieval-augmented generation (RAG): relevant passages are retrieved from an
uploaded PDF and given to the language model as context.

## Why RAG?

A language model's built-in knowledge may be out of date and does not include
private documents. RAG lets an application retrieve relevant content from a
document at question time. The model can answer using that context and point
to its source, reducing—but not eliminating—hallucinations.

## Request flow

```mermaid
flowchart LR
    PDF[Uploaded PDF] --> LOAD[pypdf]
    LOAD --> SPLIT[Overlapping text chunks]
    SPLIT --> EMBED[Gemini embeddings]
    EMBED --> FAISS[In-memory FAISS index]
    Q[User question] --> MODEL[Gemini in LangGraph]
    MODEL -->|document question| RETRIEVE[PDF retrieval tool]
    RETRIEVE --> FAISS
    FAISS --> CONTEXT[Relevant pages and passages]
    CONTEXT --> MODEL
    MODEL --> ANSWER[Answer with page citations]
    MODEL -->|math or quote question| UTIL[Calculator or stock tool]
    UTIL --> MODEL
```

## RAG concepts

- **Chunking:** Splits long pages into smaller passages that fit model context
  limits. This project uses 1,000-character chunks with 200 characters of
  overlap so nearby context is less likely to be lost at a boundary.
- **Embeddings:** Gemini maps each chunk to a vector that represents its
  semantic meaning. A question is compared with those vectors.
- **Vector store:** FAISS indexes the vectors locally in memory. It is fast for
  a single uploaded document, but the index disappears when the Streamlit
  session ends.
- **Retrieval:** The tool returns the four most similar passages. Each passage
  includes its original filename and one-based page number.
- **Grounded answer:** The system prompt asks Gemini to use retrieved passages
  for PDF questions, cite their pages, and say when the answer is not present.
  This instruction improves grounding but is not a formal guarantee.

## LangGraph and tools

`rag.py` creates a `StateGraph` with a chat node and a `ToolNode`.
`tools_condition` routes Gemini's message to the tool node when it contains a
tool call; after a tool runs, the graph returns its result to Gemini. This is
the same graph loop used in the earlier tool-calling chapters.

The graph keeps the previous chatbot's three utility tools and adds the
retrieval tool after a PDF has been indexed:

| Tool | Purpose |
| --- | --- |
| `search_uploaded_pdf` | Retrieve matching passages from the indexed PDF |
| `web_search` | Search for current public information |
| `calculator` | Add, subtract, multiply, or divide two numbers |
| `get_stock_price` | Fetch a recent quote from the Yahoo Finance chart endpoint |

These utility tools work even when no PDF is indexed. Web search and stock
quotes depend on external services; stock quotes may be delayed.

## Files and responsibilities

| File | Responsibility |
| --- | --- |
| `app.py` | Streamlit chat, PDF upload/indexing, session state, user-facing errors |
| `rag.py` | PDF parsing/chunking, Gemini embeddings, FAISS retriever, tools, graph |
| `tests/test_rag.py` | Offline tests for input validation, tools, citations, and graph routing |
| `pyproject.toml` | Dependencies managed by `uv` |
| `.env.example` | Placeholder configuration; copy to `.env` and add your key |

## Run it

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY to your own key.
uv sync
uv run streamlit run app.py
```

The workspace-root `.env` is also loaded and takes precedence over this
chapter's `.env`; an already-exported shell variable takes precedence over
both. If the root key is already configured, you can skip copying the template.

Upload a text-based PDF from the sidebar and click **Index PDF** before asking
document-specific questions. A scanned/image-only PDF needs OCR first. Each
PDF is limited to 20 MB. The uploaded bytes and FAISS index stay in session
memory and are not written to disk.

Indexing sends extracted PDF text to Google's Gemini embedding API. Chat
questions and retrieved context are sent to Gemini to generate answers; only
upload documents you are allowed to share with that service.

Run offline checks with `uv run pytest`. Tests use a fake model and retriever;
they do not need a Gemini key or make network calls.

No LangSmith tracing is configured. Your Gemini key is used for model and
embedding requests and should never be committed.
