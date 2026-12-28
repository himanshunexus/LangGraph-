# LangGraph PDF RAG Chatbot

A small Streamlit chatbot that uses Gemini and LangGraph to answer questions
from an uploaded PDF. It also includes web search, calculator, and stock-price tools.
Uploaded documents are indexed in memory for the current Streamlit session;
the PDF and its FAISS index are not saved to disk.

## Requirements

- Python 3.12–3.15
- [`uv`](https://docs.astral.sh/uv/)
- A Gemini API key

## Setup and run

From this directory:

```bash
cp .env.example .env
```

Put your real key in `.env` as `GEMINI_API_KEY=...`. Keep this file private;
Git ignores it. You can also use the workspace-root `.env`; the workspace-root
key takes precedence over this chapter's `.env`, and shell environment
variables take precedence over both.

Install dependencies and start the app:

```bash
uv sync
uv run streamlit run app.py
```

Open the local URL printed by Streamlit, upload a text-based PDF in the
sidebar, and select **Index PDF**. Ask questions in the chat. Answers about
the PDF include the source filename and page number. Scanned PDFs must be
OCR-processed before upload. PDFs are limited to 20 MB.

The chatbot can also search the public web, calculate arithmetic, and fetch a
recent stock quote. These tools depend on external services; stock quotes may
be delayed.
PDF text is sent to Google's Gemini embedding API when you index it, and
questions are sent to Gemini to generate answers. Do not upload documents that
you are not authorized to share with that service.

Run the offline tests with:

```bash
uv run pytest
```

## How RAG works here

1. `pypdf` reads each page and `RecursiveCharacterTextSplitter` creates
   overlapping chunks.
2. Gemini's `gemini-embedding-001` model converts chunks into embeddings.
3. FAISS keeps the vectors in an in-memory similarity index.
4. LangGraph lets Gemini call the PDF retrieval or one of the preserved
   web-search, calculator, and stock tools, then uses the tool result to form
   an answer.

No LangSmith configuration or tracing is used.
