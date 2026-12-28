# Nexa AI Self-RAG Notes

## Transcript map

| Transcript time | Implementation idea |
|---|---|
| 01:48–10:00 | Decide whether retrieval is needed; handle general questions directly. |
| 10:00–22:00 | Retrieve from company PDFs and grade each passage for relevance. |
| 22:00–36:00 | Generate from relevant context and reflect on evidence support. |
| 36:00–50:00 | Revise unsupported answers and check whether the response is useful. |
| 50:00–1:08:12 | Rewrite retrieval queries, cap loops, and inspect the graph in the UI. |

These labels map the requested transcript stages to code: retrieval decision, retrieval/relevance, grounded generation, support/revision, and usefulness/query rewrite.

## Setup and run

Credentials load in order from `../.env`, `~/.env`, then `19_selfrag/.env`; process variables win because `load_dotenv(..., override=False)` is used. Gemini is the only model provider. `GOOGLE_API_KEY` takes precedence over `GEMINI_API_KEY`.

```bash
cd "19_selfrag"
python3 -m pip install -r requirements.txt
python3 cli.py --bootstrap-docs
python3 cli.py --question "What is included in the Growth plan?"
python3 cli.py --question "What is the refund policy?" --web-fallback
streamlit run streamlit_app.py
pytest -q
```

`DOC_PATHS` is comma-separated and relative paths resolve from this folder. Sample PDFs are generated only when requested and are clearly labeled illustrative Nexa AI data.

## Shared retry count

`revise_answer` and `rewrite_query` share `rewrite_tries` so total corrective work is bounded at five. Separate counters could make each type of recovery more patient, but then a combined cap would still be needed to guarantee termination.

## Prompt and latency tips

Keep reflection prompts focused on one judgment and include only the question, relevant evidence, and current draft. `k=4`, 600-character chunks, and 150-character overlap are moderate defaults. Flash Lite is suitable for short structured decisions; use concise evidence and avoid repeatedly sending irrelevant passages to reduce latency and token use.
