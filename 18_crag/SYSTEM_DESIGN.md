# Corrective RAG (CRAG) System Design

## Purpose and scope

This project implements a single-question, document-grounded CRAG workflow.
Local PDFs are chunked and indexed with FAISS; Gemini grades retrieval and
generates the final answer; Tavily is used only when local evidence is
incorrect or ambiguous. The graph preserves source metadata through sentence
refinement and avoids generating an answer when no trusted evidence remains.

## Components

| Component | Responsibility |
| --- | --- |
| `config.py` | Global/local dotenv loading, key validation, model/search factories, thresholds, and network retry policy. |
| `ingestion.py` | PDF page loading, chunking, FAISS build/save/load, retriever setup. |
| `schemas.py` | Structured model outputs and typed graph state. |
| `nodes.py` | Retrieval grading, query rewriting, web search, sentence filtering, and grounded response. |
| `graph.py` | Conditional flow wiring and `run_crag(question)` entry point. |
| `cli.py` | PDF and question arguments, demo output. |

## Architecture and data flow

```mermaid
flowchart TD
    START --> retrieve[Retrieve top-k FAISS chunks]
    retrieve --> evaluate[Gemini scores each chunk]
    evaluate --> route{route_after_eval}
    route -->|correct| refine[Split to sentence strips]
    route -->|incorrect or ambiguous| rewrite[Rewrite short search query]
    rewrite --> tavily[Tavily web search]
    tavily --> refine
    refine --> filter[Gemini keeps relevant strips]
    filter --> routecrag{route_crag}
    routecrag -->|context exists| answer[Generate from refined_context only]
    routecrag -->|no context| fallback[Insufficient evidence response]
    answer --> END
    fallback --> END
```

The context delivered to the answer model is built only from kept sentence
strips. Local and web evidence use the same `Document` representation, with
source URL or PDF page metadata retained for provenance.

## Threshold and routing matrix

Scores are in `[0, 1]`; defaults are `LOWER_TH = 0.3` and `UPPER_TH = 0.7`.

| Condition over retrieved scores | Verdict | Evidence selected for refinement | Next route |
| --- | --- | --- | --- |
| Any score `> UPPER_TH` | `correct` | `good_docs` (chunks `> LOWER_TH`) | Refine locally; skip web search. |
| Every score `< LOWER_TH` | `incorrect` | `web_docs` only | Rewrite, search Tavily, then refine web evidence. |
| Otherwise | `ambiguous` | `good_docs + web_docs` | Rewrite, search Tavily, and refine both sources. |
| No retrieved chunks | `incorrect` | `web_docs` only | Rewrite and search Tavily. |

The strict comparisons are intentional. A score equal to `LOWER_TH` is not a
good chunk and is not strictly below the lower threshold, so it makes the
verdict ambiguous unless another chunk is above the upper threshold. A score
equal to `UPPER_TH` does not establish a correct verdict. A chunk is kept only
when `score > LOWER_TH`.

## Configuration and persistence

Credentials are read without overriding existing environment variables, in
this order: workspace-root `.env`, user `~/.env`, then local `.env`. Set
`GOOGLE_API_KEY` or `GEMINI_API_KEY`, plus `TAVILY_API_KEY` for the web
fallback. `GEMINI_MODEL` defaults to `gemini-2.5-flash-lite`; model catalogs and
availability vary, so verify the exact ID in the selected Google AI project.

`PDF_PATHS` or repeated `--pdf` arguments identify source files; there are no
hard-coded PDF paths. The FAISS index defaults under `CRAG_DATA_DIR` (or the
chapter's `data` directory) and can be relocated. The index's metadata pickle
is loaded with LangChain's dangerous-deserialization option; use only trusted
indexes.

## Failure modes and controls

| Failure mode | Handling |
| --- | --- |
| Empty local retrieval | Classify as `incorrect`, attempt web fallback, then return an insufficient-evidence response if nothing survives. |
| Irrelevant/noisy PDF chunks | Grade chunks and filter sentence strips before generation; filtering is per sentence for clarity. |
| No Tavily results | Keep `web_docs` empty and return the no-evidence response if no local evidence applies. |
| Tavily 408/429/5xx | Bounded exponential backoff; if exhausted, propagate the error rather than pretending search succeeded. |
| Tavily invalid key or non-transient 4xx | Do not retry; surface the provider error. |
| Gemini `RemoteProtocolError`, read/connect reset, or timeout | Retry the affected invocation with a small bounded exponential backoff. HTTP/API authentication and validation errors are not transport retries. |
| Empty rewritten query | Fail explicitly instead of making a vague web request. |
| Long documents / many sentence strips | Current implementation makes one filter call per sentence; this can increase latency and token cost. Consider batching or a local relevance model. |
| Missing PDF or index | Explain how to set `PDF_PATHS` / `--pdf`; do not use a fabricated corpus. |

The retry policy catches standard `httpx.TransportError`, optional `httpx2`
transport errors, and Tavily's requests connection/time-out errors. It retries
only known transient Tavily HTTP statuses. Each attempt is bounded; exhausted
errors are re-raised.

## Trade-offs and production considerations

- **Per-chunk grading:** Improves explicit routing, but `k` additional Gemini
  calls per question. Batch grading when latency or cost dominates.
- **Per-sentence filtering:** Produces compact grounded context and visible
  provenance, at the cost of one model call per sentence.
- **FAISS local index:** Simple and fast for a learning project; it is local
  process/storage state, not a shared multi-tenant vector service.
- **Tavily fallback:** Adds current external evidence when local documents do
  not suffice, but introduces external availability, rate limits, and source
  quality concerns.
- **Grounded answer:** The model receives only `refined_context`; it is still
  probabilistic, so high-impact answers need citations and human review.

For production, add index/version metadata, source allowlists and citation
validation, persistent graph checkpoints for long workflows, request and token
budgets, per-user data isolation, retention policies, observability, and an
editorial review gate.
