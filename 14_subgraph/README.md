# LangGraph Subgraphs with Gemini

This chapter compares two ways to connect a translation subgraph to a parent
LangGraph:

1. **Isolated state:** a parent node maps its English answer to the child's
   `input_text`, invokes the subgraph, then maps `translated_text` back to
   `hindi_answer`.
2. **Shared state:** the child and parent use the same `SharedState` schema,
   so the compiled subgraph can be attached directly as a parent node.

Both workflows use Gemini `gemini-3.5-flash-lite` to answer a question in
English and translate the answer into Hindi.

## Setup and run

The app reads `GOOGLE_API_KEY` or `GEMINI_API_KEY` from the workspace-root
`.env` or this folder's `.env`. To create a local template:

```bash
cp .env.example .env
```

Set one key in `.env`, then install and run both examples:

```bash
uv sync
uv run python subgraphs.py
```

The script prints the question, English answer, and Hindi translation for each
graph. It makes live Gemini API calls.

Run the offline tests with:

```bash
uv run pytest
```

The tests use a fake model and do not need an API key or make network calls.
