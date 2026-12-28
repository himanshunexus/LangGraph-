# Corrective RAG with LangGraph

This chapter demonstrates retrieval grading, query rewriting, Tavily fallback,
sentence-level evidence refinement, and grounded answer generation.

## Configure

Credentials are loaded in order from the workspace `.env`, `~/.env`, then this
folder's `.env`. Existing environment variables win. Required keys are
`GOOGLE_API_KEY` (or `GEMINI_API_KEY`) and `TAVILY_API_KEY`.

```bash
cp .env.example .env
```

Set `PDF_PATHS` in the environment as paths separated by the platform path
separator, or pass PDFs with `--pdf`. The FAISS index defaults to this
chapter's `data/faiss_index`; set `CRAG_DATA_DIR` or use `--data-dir` to move
it. No PDF is bundled or assumed.

Install and run from this folder:

```bash
python -m pip install -r requirements.txt
python cli.py --pdf "/path/to/your/ml-book.pdf"
```

Use `--question "..."` to run a specific question; repeat `--question` for
multiple inputs. To use an existing index, omit `--pdf` and keep the same data
directory.

The default `GEMINI_MODEL` is `gemini-2.5-flash-lite`. Check that exact model
ID is available to your Google AI project; override it with `GEMINI_MODEL` if
your account exposes a different Flash Lite model.

Run deterministic tests with `python -m pytest`. They use fake model, search,
and retriever clients and do not call Google or Tavily.
