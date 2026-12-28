# Long-Term Memory in LangGraph

Six small scripts show how to store user memories independently of
conversation threads, retrieve them semantically, extract/deduplicate facts,
and use either an in-memory or PostgreSQL-backed store. Gemini
`gemini-3.5-flash-lite` handles chat and structured extraction.

## Setup

```bash
cp .env.example .env
```

Set `GOOGLE_API_KEY` in `.env`. The shared helper also accepts
`GEMINI_API_KEY`. Install requirements in the Python environment you plan to
use:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run examples from this directory:

```bash
python 01_memory_store_basics.py
python 02_semantic_search_store.py
python 03_read_memory_chat_node.py
python 04_extract_dedup_memories.py
python 05_merged_remember_chat_graph.py
```

The semantic examples use Gemini embeddings model `gemini-embedding-001`
with 768 dimensions. Embedding and model calls require a valid API key.

## PostgreSQL-backed store

The Compose file uses PostgreSQL 16 with pgvector support for semantic
indexes:

```bash
docker compose up -d
python 06_postgres_store_production.py
```

If another chapter already uses port 5432, start this database on a different
host port, for example `POSTGRES_PORT=5433 docker compose up -d`, and update
`DB_URI` in the production example to match. The same
user namespace can then be read from another thread or after a script restart.
`docker compose down` preserves the named data volume; `docker compose down -v`
deletes it.

Run the offline tests with `pytest`. Tests use fake models/embeddings and do
not require Gemini API calls or PostgreSQL.
