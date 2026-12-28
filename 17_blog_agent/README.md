# Blog Writing Agent

This chapter evolves a LangGraph blog writer from a basic orchestrator to a
research-aware workflow with parallel section writers and a reducer subgraph.
Gemini `gemini-3.5-flash` handles routing, planning, drafting, and visual
planning. Tavily is called only when the router selects research.

## Setup

The workspace-root `.env` is checked first; this chapter's `.env` fills in
missing credentials. Required values are `GOOGLE_API_KEY` (or
`GEMINI_API_KEY`) and `TAVILY_API_KEY`. Copy the example only if you want a
chapter-local file:

```bash
cp .env.example .env
```

Install dependencies in the environment used to run the examples:

```bash
python -m pip install -r requirements.txt
```

## Run

From this chapter directory:

```bash
python stages/01_basic_orchestrator.py
python stages/02_rich_planning_router.py
python graph.py
streamlit run app.py
```

The complete graph can run with `research_mode` set to `auto`,
`closed_book`, `hybrid`, or `open_book`. Markdown downloads include the PNG
illustrations as data URLs. Images are local Pillow-rendered editorial cards
from Gemini's visual plan; no external image-generation service is called.

Run the offline workflow tests with:

```bash
python -m pytest
```

Tests inject fake model and search clients and make no API requests.
