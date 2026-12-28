# CRAG Study Notes

Corrective RAG grades retrieved chunks before generation. Strong local evidence
is refined directly; weak or uncertain evidence triggers a rewritten web
search; only sentence-level evidence that passes a relevance filter reaches
the answer model.

## Four transcript stages

1. **Retrieve and grade.** `retrieve_node` gets `k=4` FAISS chunks.
   `evaluate_docs_node` asks Gemini for a 0-1 score and reason per chunk.
2. **Correct retrieval.** `route_after_eval` sends `correct` directly to
   refinement. `incorrect` and `ambiguous` pass through `rewrite_query_node`
   and Tavily web search.
3. **Refine evidence.** `refine_node` splits selected document passages into
   sentence strips, asks `FilterDecision` for each, deduplicates kept text, and
   records source labels in `refined_context`.
4. **Generate from context.** `generate_node` only receives the question and
   `refined_context`; if no evidence survives, the graph returns a clear
   insufficient-evidence answer without asking Gemini to guess.

## Key defaults

| Setting | Default | Purpose |
| --- | ---: | --- |
| `UPPER_TH` | `0.7` | A score strictly above this is confidently relevant. |
| `LOWER_TH` | `0.3` | A score strictly above this is retained as useful. |
| Chunk size | `900` | Character count per indexed chunk. |
| Chunk overlap | `150` | Shared characters between adjacent chunks. |
| `k` | `4` | Number of retrieved chunks graded per question. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Configurable Flash Lite chat model; an environment value takes precedence. |
| Embedding model | `models/gemini-embedding-001` | Configurable vector embedding model. |

Threshold comparisons are deliberately strict:

- `score > UPPER_TH` makes the overall verdict `correct`.
- `score < LOWER_TH` for every retrieved chunk makes it `incorrect`.
- Otherwise the verdict is `ambiguous`.
- A chunk is retained only for `score > LOWER_TH`.
- Thus `score == LOWER_TH` is not retained and prevents the all-below test;
  it contributes to `ambiguous` unless another chunk makes the verdict
  `correct`. `score == UPPER_TH` is not enough for `correct`.

## Running and operational notes

`PDF_PATHS` is a comma-separated environment variable. Relative paths resolve
from this project directory. Alternatively, pass repeated `--pdf` arguments.
The sample bootstrapper downloads three open-access arXiv papers, checks each
for a non-empty `%PDF-` header, and updates only `PDF_PATHS` in the local `.env`:

```bash
python scripts/download_pdfs.py
```

Run a CLI query with configured PDFs or explicit `--pdf` arguments:

```bash
python cli.py --question "What is retrieval-augmented generation?"
python cli.py --pdf data/attention_is_all_you_need.pdf --question "What is attention?"
```

Launch the interactive app from `18_crag` with:

```bash
streamlit run streamlit_app.py
```

The FAISS index is saved under the configured data directory and reused on
later runs. Loading the local FAISS index enables pickle deserialization; only
load an index you created or otherwise trust.

Global `.env` files are loaded before the local example `.env`, all with
`override=False`, so shell-provided keys take precedence. `GOOGLE_API_KEY` is
preferred, with `GEMINI_API_KEY` as fallback.

Sentence-level filtering makes relevance decisions auditable and reduces
context noise, but each sentence adds a model request, latency, and cost.
For production, batch strips into one structured-output call while preserving
per-sentence decisions, or use a local/classifier filter. Very long PDF chunks
may split into many sentences.

Gemini and Tavily calls use bounded exponential retries for transient HTTP
transport failures. Tavily transient HTTP statuses (408, 429, 5xx) are retried;
authentication and other non-retryable errors remain visible. A persistent
`RemoteProtocolError` should also prompt checking Python/provider SDK
compatibility, TLS, DNS, proxy settings, and service availability.
