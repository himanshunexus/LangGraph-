# Blog Writing Agent: Planning Before Writing

This chapter builds a blog writer in four learning stages. A request is routed
first, research is conditional, a plan is made before drafting, and section
writers run in parallel. Gemini `gemini-3.5-flash` handles routing, planning,
writing, and visual planning. Tavily supplies external evidence only when
research is selected.

## Architecture

```mermaid
flowchart TD
    START --> router
    router -->|closed book| orchestrator
    router -->|research needed| research
    research --> orchestrator
    orchestrator -->|Send per Task| worker1[worker]
    orchestrator -->|Send per Task| worker2[worker]
    worker1 --> reducer[Reducer subgraph]
    worker2 --> reducer
    subgraph reducer[Reducer subgraph]
      merge_sections --> plan_images --> generate_images --> assemble_markdown
    end
    reducer --> END
```

The `Send` fan-out gives each worker one task and the shared article context.
Section results use an append reducer, then the reducer sorts them using each
task's explicit `order` before assembling the article. A small parent node
invokes the reducer subgraph with only its required inputs and maps its output
back, avoiding accidental re-appending of the parent's existing list state.

### State and parallel work

```text
topic + audience + tone
           |
        router -------- closed_book ---------+
           |                                  |
       research (optional)                    |
           +-------------------> orchestrator |
                              /    |    \      |
                         Send(Task...)         |
                              \    |    /      |
                         parallel workers <----+
                                  |
                  merge -> image plan -> visuals -> Markdown
```

`schemas.py` defines the Pydantic contracts and TypedDict graph state.
`operator.add` combines evidence, worker sections, image assets, and stage
events. Each parallel worker returns a one-element section list; the reducer
orders by `Task.order` instead of relying on nondeterministic completion order.

## Stage 1: Basic orchestrator

**Problem solved:** A long article is easier to write as independently
manageable sections than as one unconstrained generation.

**How it works:** The planner returns a structured `Plan`. A conditional
function returns one `Send("worker", ...)` per `Task`; the workers draft their
sections concurrently, and a join node sorts and combines them.

**Key APIs:**

```python
plan = model.with_structured_output(Plan).invoke(prompt)
return [Send("worker", {"topic": topic, "task": task}) for task in plan.tasks]
```

**Trade-offs:** Parallel drafting lowers wall-clock latency for many sections
and keeps prompts focused. The drafts may repeat ideas or differ in style; the
join step orders but does not deeply edit them. There is no source research.

**Production use:** Good for a first draft where section independence is high.
Add an editorial pass, token budgets, and retries before publication.

## Stages 2-3: Rich planning, routing, and research

**Problem solved:** Not every topic needs browsing, but current or source-based
claims should not be invented.

**How it works:** A structured `RouterDecision` chooses `closed_book`,
`hybrid`, or `open_book` and suggests search queries. The user can override
with the Streamlit selector: `closed_book` skips Tavily, `open_book` forces
research, and `hybrid` honors the router's decision. Tavily results are
deduplicated by canonical URL and represented as `EvidenceItem`s.

**Key APIs:**

```python
decision = model.with_structured_output(RouterDecision).invoke(prompt)
results = TavilySearch(max_results=5).invoke({"query": query})
```

Workers are instructed to cite only supplied evidence URLs. When results are
empty or unusable, the workflow records a visible warning and writers proceed
without citations rather than fabricating sources.

**Trade-offs:** Conditional research saves latency and search cost for
timeless topics. Search quality, stale pages, and irrelevant snippets remain
risks; URL deduplication does not validate source authority.

**Production use:** Add domain allowlists, recency filters, source-quality
scoring, citation validation, and rate limits for research-heavy content.

## Stage 4: Complete graph and reducer subgraph

**Problem solved:** A practical workflow needs planning, evidence, concurrent
drafting, deterministic assembly, and visuals while remaining inspectable.

**How it works:** The top-level graph routes to optional research, plans a
non-empty list of tasks, fans out workers using `Send`, then invokes a reducer
subgraph:

```mermaid
flowchart LR
    START --> router -->|optional| research --> orchestrator
    router -->|closed book| orchestrator
    orchestrator --> workers[parallel Send workers]
    workers --> merge_sections --> plan_images --> generate_images
    generate_images --> assemble_markdown --> END
```

The image planner is Gemini structured output. `generate_images` currently
uses Pillow to render small local editorial PNG cards from each visual prompt;
it is a deterministic fallback, not an image-generation model. It needs no
third-party image service or additional credential. Replace this node with an
image API adapter if photorealistic or prompt-generated artwork is needed.

`ImageSpec.placement_after` can refer to a planned task id. Unknown placement
ids fall back to the end of the article instead of dropping the image. The
assembled Markdown embeds PNGs as data URLs, which keeps the `.md` download
self-contained.

**Trade-offs:** A reducer subgraph makes the joining/editing/visual stages
explicit and reusable. Embedded image data increases Markdown size, and the
Pillow cards are illustrative placeholders rather than generated artwork.

**Production use:** Persist workflow checkpoints for long runs, validate
structured outputs, cap article/image sizes, and replace embedded data with
hosted asset URLs or a ZIP bundle for large images.

## Streamlit UI

`app.py` accepts topic, audience, tone, and research-mode override. It streams
graph value snapshots and displays the latest stage event, renders the final
Markdown and inline PNGs, and offers a `.md` download. Runtime errors (including
missing credentials and provider errors) are displayed rather than converted
to successful-looking output.

## Gemini transport resilience

`app.py` uses `@st.cache_resource` for the compiled graph. That graph is created
once per Streamlit process and reused across reruns; the structured router,
planner, and image-planner runnables all wrap the same `ChatGoogleGenerativeAI`
model and underlying Google GenAI client. This reuse is intentional. On Python
3.15, the installed Google SDK can use the `httpx2` fork, whose exception types
are distinct from standard `httpx` exceptions.

`settings.invoke_with_transport_retry` retries only `httpx.TransportError` (and
`httpx2.TransportError` when available), which includes remote protocol,
connection, and read failures. It makes at most three outer attempts with
exponential backoff and jitter. Authentication and HTTP/API errors such as 400
or 401 are not transport exceptions and are propagated immediately. The
Gemini model also has a 60-second request timeout and two SDK attempts, keeping
the total retry budget bounded.

The Google SDK owns its HTTP clients; `client_args` configures a two-second
keep-alive expiry to reduce reuse of idle sockets that may have been closed by
the server. The helper follows `GOOGLE_GENAI_HTTP_CLIENT` if explicitly set
and otherwise prefers `httpx2` when installed. Avoid assigning a new private
`model.client` after a failure: the structured runnables capture the model's
client, and manual replacement risks inconsistent clients or leaked pools.
The retry keeps the existing client; the failed connection is discarded by its
pool before a subsequent request.

Python 3.15 support depends on compatible `langchain-google-genai`,
`google-genai`, and HTTP transport releases. If failures persist after retries,
upgrade those packages together in the active virtual environment and test the
same workload; this application-level retry cannot repair a broken TLS,
proxy, DNS, or provider connection.

## Failure modes and recovery

| Failure | Behavior |
| --- | --- |
| Missing `GOOGLE_API_KEY` / `GEMINI_API_KEY` | Fail clearly before model use. |
| Missing `TAVILY_API_KEY` when research is selected | Raise an actionable configuration error. |
| Tavily returns no results | Record a warning; draft without web evidence or fabricated citations. |
| Router returns no queries for open-book mode | Search the original topic as a fallback query. |
| Planner returns no tasks | Stop with a validation error; do not produce an empty article. |
| Visual plan refers to an unknown section id | Append that image at the end of the article. |
| Image-generation provider is unavailable | Current Pillow renderer is local and deterministic; replace it with a provider adapter if needed. |
| Parallel workers finish in a different order | Sort results by the explicit `Task.order`. |

## Production checklist

- Load API keys from a secret manager in deployed environments; keep `.env`
  files out of version control.
- Add bounded retries, request timeouts, concurrency limits, quotas, and
  structured logging for Gemini and Tavily.
- Validate the research router and cited URLs; treat search snippets as
  untrusted input and require factual review before publication.
- Add a human editorial approval step before publishing.
- Set output/token limits for plans, sections, and embedded images.
- Persist long-running graph state and define retention policies.
- Monitor empty search rates, source quality, per-stage latency, and generation
  costs.
- Test prompts and citation behavior with representative topics, including
  closed-book, hybrid, open-book, and empty-search scenarios.
