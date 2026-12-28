# Short-Term Memory in LangGraph

Five small scripts demonstrate conversation state, thread isolation,
PostgreSQL persistence, message trimming, deletion, and summarization with
Gemini `gemini-3.5-flash-lite`.

## Setup

```bash
cp .env.example .env
```

Set `GOOGLE_API_KEY` in `.env`. The shared helper also accepts
`GEMINI_API_KEY`. Install packages with:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install the requirements into the interpreter you actually use to run the
scripts. If your workspace `.venv` is already active, run
`python -m pip install -r requirements.txt` here instead of creating another
environment.

Run any example from this folder:

```bash
python 01_in_memory_checkpointer.py
python 03_trim_messages.py
python 04_delete_messages.py
python 05_summarization_workflow.py
```

For PostgreSQL, start the local database, wait until its health check passes,
then run the persistence example:

```bash
docker compose up -d
python 02_postgres_persistence.py
```

`02_postgres_persistence.py` stores a named conversation thread in PostgreSQL.
Restarting the script and using the same `thread_id` reads the earlier
checkpoint. `docker compose down` stops the container but preserves its
named volume; `docker compose down -v` also deletes that database data.

All five examples call Gemini when run. The offline tests use a fake model
and do not need an API key or PostgreSQL:

```bash
pytest
```
