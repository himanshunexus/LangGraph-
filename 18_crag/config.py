"""Shared configuration, Gemini/Tavily factories, and transient retries."""

import importlib
import logging
import os
from pathlib import Path
import random
import re
import time
from typing import Any

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

import httpx
import requests

try:
    import httpx2
except ImportError:
    httpx2 = None

PROJECT_DIR = Path(__file__).resolve().parent
LOCAL_ENV = PROJECT_DIR / ".env"
GLOBAL_ENV_FILES = (PROJECT_DIR.parent / ".env", Path.home() / ".env")
logger = logging.getLogger(__name__)

for env_file in (*GLOBAL_ENV_FILES, LOCAL_ENV):
    if env_file.is_file():
        load_dotenv(env_file, override=False)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
# Verify GEMINI_MODEL is enabled for the target Google AI project before use.
EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001"
)
_raw_pdf_paths = os.getenv("PDF_PATHS", "").strip()
if "," in _raw_pdf_paths:
    _configured_pdf_paths = _raw_pdf_paths.split(",")
elif os.pathsep in _raw_pdf_paths:
    # Continue accepting older path-separator-delimited settings.
    _configured_pdf_paths = _raw_pdf_paths.split(os.pathsep)
else:
    _configured_pdf_paths = [_raw_pdf_paths] if _raw_pdf_paths else []
PDF_PATHS = tuple(
    (Path(value.strip()).expanduser()
     if Path(value.strip()).expanduser().is_absolute()
     else PROJECT_DIR / Path(value.strip()).expanduser())
    for value in _configured_pdf_paths
    if value.strip()
)
DATA_DIR = Path(os.getenv("CRAG_DATA_DIR", str(PROJECT_DIR / "data"))).expanduser()
FAISS_INDEX_DIR = Path(
    os.getenv("FAISS_INDEX_DIR", str(DATA_DIR / "faiss_index"))
).expanduser()

UPPER_TH = 0.7
LOWER_TH = 0.3
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
K = 4

TRANSIENT_NETWORK_ERRORS = (
    httpx.TransportError,
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
) + ((httpx2.TransportError,) if httpx2 is not None else ())
RETRYABLE_TAVILY_STATUSES = {408, 429, 500, 502, 503, 504, 529}


def validate_required_keys(*, require_tavily: bool = False) -> None:
    """Validate credentials needed by the components being constructed."""
    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        raise RuntimeError(
            "Set GOOGLE_API_KEY or GEMINI_API_KEY in the environment, "
            f"{GLOBAL_ENV_FILES[0]}, {Path.home() / '.env'}, or {LOCAL_ENV}."
        )
    if require_tavily and not os.getenv("TAVILY_API_KEY"):
        raise RuntimeError(
            "Set TAVILY_API_KEY in the environment, a global .env file, "
            f"or {LOCAL_ENV}."
        )


def _http_client_args() -> dict[str, Any]:
    """Use the selected HTTPX implementation and expire idle connections quickly."""
    backend = os.getenv("GOOGLE_GENAI_HTTP_CLIENT", "auto").strip().lower()
    if backend == "httpx":
        transport = importlib.import_module("httpx")
    elif backend == "httpx2":
        transport = importlib.import_module("httpx2")
    else:
        try:
            transport = importlib.import_module("httpx2")
        except ImportError:
            transport = importlib.import_module("httpx")
    return {
        "limits": transport.Limits(
            max_connections=20,
            max_keepalive_connections=10,
            keepalive_expiry=2.0,
        )
    }


def create_chat_model() -> ChatGoogleGenerativeAI:
    validate_required_keys()
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"),
        temperature=0,
        timeout=60.0,
        max_retries=2,
        client_args=_http_client_args(),
    )


def create_embeddings() -> GoogleGenerativeAIEmbeddings:
    validate_required_keys()
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"),
    )


def create_tavily_search():
    validate_required_keys(require_tavily=True)
    from langchain_tavily import TavilySearch

    return TavilySearch(max_results=5, handle_tool_error=False)


def _retryable_tavily_status(error: ValueError) -> bool:
    match = re.match(r"Error (\d{3}):", str(error))
    return bool(match and int(match.group(1)) in RETRYABLE_TAVILY_STATUSES)


def invoke_with_retry(
    runnable: Any,
    input: Any,
    *,
    operation: str,
    retry_tavily_status: bool = False,
    max_attempts: int = 3,
) -> Any:
    """Retry transport errors; optionally retry only known transient Tavily statuses."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")

    for attempt in range(1, max_attempts + 1):
        try:
            return runnable.invoke(input)
        except TRANSIENT_NETWORK_ERRORS as error:
            retry_error: Exception = error
        except ValueError as error:
            if not retry_tavily_status or not _retryable_tavily_status(error):
                raise
            retry_error = error

        if attempt == max_attempts:
            logger.error("%s failed after %d attempts.", operation, attempt)
            raise retry_error

        delay = min(0.5 * (2 ** (attempt - 1)), 4.0)
        delay += random.uniform(0.0, 0.25)
        logger.warning(
            "Transient failure during %s (attempt %d/%d); retrying in %.2fs.",
            operation,
            attempt,
            max_attempts,
            delay,
        )
        time.sleep(delay)
