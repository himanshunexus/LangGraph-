"""Environment loading and shared Gemini model setup."""

import importlib
import logging
import os
from pathlib import Path
import random
import time
from typing import Any

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

import httpx

try:
    import httpx2
except ImportError:
    httpx2 = None

PROJECT_DIR = Path(__file__).resolve().parent
WORKSPACE_ENV = PROJECT_DIR.parent / ".env"
LOCAL_ENV = PROJECT_DIR / ".env"
MODEL_NAME = "gemini-3.5-flash"
logger = logging.getLogger(__name__)

TRANSIENT_TRANSPORT_ERRORS = (httpx.TransportError,) + (
    (httpx2.TransportError,) if httpx2 is not None else ()
)


def load_environment() -> None:
    """Load workspace credentials first, then fill missing values locally."""
    if WORKSPACE_ENV.is_file():
        load_dotenv(WORKSPACE_ENV, override=False)

    google_missing = not (
        os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    )
    tavily_missing = not os.getenv("TAVILY_API_KEY")
    if google_missing or tavily_missing:
        if LOCAL_ENV.is_file():
            load_dotenv(LOCAL_ENV, override=False)


def google_api_key() -> str:
    load_environment()
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError(
            f"Set GOOGLE_API_KEY in {WORKSPACE_ENV} or {LOCAL_ENV}."
        )
    return key


def _http_client_args() -> dict[str, Any]:
    """Choose the same HTTPX backend as google-genai and expire idle sockets."""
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
    """Create the required Gemini model without making a network request."""
    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=google_api_key(),
        temperature=0.3,
        timeout=60.0,
        max_retries=2,
        client_args=_http_client_args(),
    )


def invoke_with_transport_retry(
    runnable: Any,
    input: Any,
    *,
    operation: str,
    max_attempts: int = 3,
) -> Any:
    """Retry only transient HTTP transport failures, not API/auth errors."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")

    for attempt in range(1, max_attempts + 1):
        try:
            return runnable.invoke(input)
        except TRANSIENT_TRANSPORT_ERRORS as error:
            if attempt == max_attempts:
                logger.error(
                    "Gemini %s failed after %d attempts (%s).",
                    operation,
                    attempt,
                    type(error).__name__,
                )
                raise

            delay = min(0.5 * (2 ** (attempt - 1)), 4.0)
            delay += random.uniform(0.0, 0.25)
            logger.warning(
                "Transient transport error during Gemini %s "
                "(attempt %d/%d, %s); retrying in %.2fs.",
                operation,
                attempt,
                max_attempts,
                type(error).__name__,
                delay,
            )
            time.sleep(delay)


load_environment()
