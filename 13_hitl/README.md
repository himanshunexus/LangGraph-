# Human-in-the-Loop with LangGraph

Two Gemini-powered LangGraph examples demonstrate how a graph can pause for
human review and resume from its saved state:

1. **Question approval:** approve or reject a question before Gemini answers.
2. **Tool approval:** review a simulated stock-purchase tool call before it
   returns an approved or cancelled result. It never places a real trade.

## Setup

From this directory:

```bash
cp .env.example .env
```

Set `GEMINI_API_KEY` in `13_hitl/.env`, or use the workspace-root `.env`.
The model is `gemini-3.5-flash-lite`. Keep API keys private; `.env` is ignored.

Install dependencies and run the Streamlit app:

```bash
uv sync
uv run streamlit run app.py
```

Open the local Streamlit URL. In **Approve before answering**, submit a
question and choose **Approve and answer** or **Reject question**. In
**Approve a tool action**, ask to stage a purchase, inspect the proposed
symbol and quantity, then approve or reject the simulation.

Run the offline graph tests with:

```bash
uv run pytest
```

The examples use LangGraph's in-memory checkpointer for learning. Paused state
is lost when the process exits; use a durable checkpointer for production.
