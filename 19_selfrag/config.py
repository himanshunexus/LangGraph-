"""Configuration and Gemini/Tavily factories for Nexa AI Self-RAG."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent
for env_file in (PROJECT_DIR.parent / ".env", Path.home() / ".env", PROJECT_DIR / ".env"):
    if env_file.is_file():
        load_dotenv(env_file, override=False)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
K = int(os.getenv("K", "4"))
MAX_RETRIES = 5
DATA_DIR = Path(os.getenv("SELFRAG_DATA_DIR", str(PROJECT_DIR / "data"))).expanduser()
INDEX_DIR = Path(os.getenv("SELFRAG_INDEX_DIR", str(DATA_DIR / "faiss_index"))).expanduser()

def _paths(value: str) -> tuple[Path, ...]:
    result = []
    for item in value.split(","):
        if item.strip():
            path = Path(item.strip()).expanduser()
            result.append(path if path.is_absolute() else PROJECT_DIR / path)
    return tuple(result)

DOC_PATHS = _paths(os.getenv("DOC_PATHS", "documents/company_profile.pdf,documents/company_policies.pdf,documents/product_pricing.pdf"))

def validate_google_key() -> str:
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("Set GOOGLE_API_KEY or GEMINI_API_KEY in ../.env, ~/.env, 19_selfrag/.env, or the process environment.")
    return key

def create_chat_model():
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=GEMINI_MODEL, google_api_key=validate_google_key(), max_retries=0, timeout=60)

def create_embeddings():
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    return GoogleGenerativeAIEmbeddings(model=GEMINI_EMBEDDING_MODEL, google_api_key=validate_google_key())

def create_tavily_search():
    if not os.getenv("TAVILY_API_KEY"):
        raise RuntimeError("TAVILY_API_KEY is required only when web fallback is enabled.")
    from langchain_tavily import TavilySearch
    return TavilySearch(max_results=5, handle_tool_error=False)
