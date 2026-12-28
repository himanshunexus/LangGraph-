import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


MODEL_NAME = "gemini-3.5-flash-lite"


def create_model():
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set GOOGLE_API_KEY in this folder's .env file before running."
        )
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=api_key,
        vertexai=False,
    )
