# Notes: Human-in-the-Loop with LangGraph

Human-in-the-Loop (HITL) adds human judgment at points where an AI system
should not act alone. This chapter divides the topic into the reasons for
oversight, common review patterns, LangGraph's pause/resume mechanism, and two
working approval examples.

## 1. Why involve a human?

Language models can misunderstand ambiguous requests, misread data, or
generate incorrect answers. In consequential workflows, a confident answer
does not make the model accountable for its effects. Human review adds a
decision-maker before the system continues.

HITL can improve:

- **Reliability:** a person can catch ambiguous instructions or mistakes.
- **Safety:** sensitive or irreversible actions can be stopped before they run.
- **Accountability:** an authorized person owns the approval decision.
- **Trust and alignment:** drafts can be corrected for tone, policy, and context.

Human approval reduces risk; it does not guarantee that a workflow is correct.

## 2. Common HITL patterns

| Pattern | What the human does | Example |
| --- | --- | --- |
| Action approval | Approves or rejects before an action | Confirm a payment or deletion |
| Output review/editing | Reviews or changes a generated draft | Edit a support reply before sending |
| Ambiguity clarification | Supplies missing details | Confirm which date “next Friday” means |
| Escalation | Takes over a case the assistant cannot safely resolve | Route a sensitive request to a specialist |

This chapter implements approval gates. The other patterns are design
alternatives for situations where a yes/no approval is not enough.

## 3. LangGraph pause and resume

Three pieces work together:

1. **`interrupt(payload)`** pauses execution and exposes a review payload to the
   application.
2. **A checkpointer** saves graph state while paused. The examples use
   `InMemorySaver`, which lasts only while the Python process is running.
3. **`Command(resume=value)`** supplies the human's decision and resumes the
   paused graph.

Every initial call and resume must use the same `thread_id`:

```python
config = {"configurable": {"thread_id": "approval-thread"}}
paused = graph.invoke(initial_input, config=config)

if paused.get("__interrupt__"):
    payload = paused["__interrupt__"][0].value
    result = graph.invoke(
        Command(resume={"approved": True}),
        config=config,
    )
```

The application reads `__interrupt__` and presents its payload. LangGraph
restores the saved state and continues at the interruption point. Interrupting
code may be replayed when resumed, so do not perform a non-idempotent
side-effect before `interrupt()`.

## 4. Example A: approve a question before Gemini answers

`build_question_approval_graph()` has one node. It:

1. Reads the question from graph state.
2. Calls `interrupt()` with a structured payload containing the reason and
   question.
3. Returns a “not approved” response without calling Gemini when rejected.
4. Calls Gemini only after an explicit approval.

This demonstrates an approval gate around model processing. It is not a
substitute for access control or content-safety checks.

## 5. Example B: approve a tool action

The second graph uses a normal tool-calling loop:

```text
Gemini chat node → ToolNode → Gemini chat node
                         ↘ interrupt for approval
```

`purchase_stock` validates the symbol and quantity, then interrupts with the
proposed action. It returns either an approved or cancelled result after
resumption. **This is strictly a simulation:** the tool never calls a broker,
places an order, or moves money. A real financial integration requires a
separate trusted service, authorization checks, limits, audit logging, and
additional confirmation controls.

## 6. Files in this chapter

| File | Responsibility |
| --- | --- |
| `hitl.py` | Gemini setup, approval graphs, and the simulated purchase tool |
| `app.py` | Streamlit approval controls and graph resume flow |
| `tests/test_hitl.py` | Offline tests for pause, approval, rejection, and tool results |
| `pyproject.toml` | Python dependencies and `uv` project metadata |
| `.env.example` | Safe Gemini configuration template |

## 7. Run and test

```bash
cp .env.example .env
# Set GEMINI_API_KEY in .env, unless it is already set at the workspace root.
uv sync
uv run streamlit run app.py
```

Run `uv run pytest` for offline tests. The tests use a fake model and do not
need an API key or make network calls.

For durable approvals across process restarts, replace `InMemorySaver` with a
supported persistent checkpointer and keep the same stable thread identifier.
