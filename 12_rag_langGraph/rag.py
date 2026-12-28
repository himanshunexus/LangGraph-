from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path
from typing import Annotated, TypedDict

import requests
from ddgs import DDGS
from ddgs.exceptions import RatelimitException, TimeoutException
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AnyMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pypdf import PdfReader


DEFAULT_MODEL = "gemini-3.5-flash-lite"
MAX_PDF_BYTES = 20 * 1024 * 1024
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(WORKSPACE_ROOT / ".env")
load_dotenv(Path(__file__).resolve().parent / ".env")


class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def load_pdf_chunks(pdf_bytes: bytes, filename: str) -> list[Document]:
    """Load a PDF and split its pages into overlapping, searchable chunks."""
    if not pdf_bytes:
        raise ValueError("The selected PDF is empty.")
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise ValueError("PDFs must be 20 MB or smaller.")
    if b"%PDF-" not in pdf_bytes[:1024]:
        raise ValueError("The selected file does not look like a valid PDF.")

    reader = PdfReader(BytesIO(pdf_bytes))
    documents = [
        Document(
            page_content=page.extract_text() or "",
            metadata={"source": Path(filename).name, "page": page_number},
        )
        for page_number, page in enumerate(reader.pages)
    ]

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True,
    ).split_documents(documents)
    chunks = [chunk for chunk in chunks if chunk.page_content.strip()]
    if not chunks:
        raise ValueError(
            "No readable text was found. Scanned PDFs need OCR before upload."
        )
    return chunks


def create_retriever(
    pdf_bytes: bytes,
    filename: str,
    api_key: str,
):
    chunks = load_pdf_chunks(pdf_bytes, filename)
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=api_key,
    )
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )


def create_retrieval_tool(retriever):
    @tool
    def search_uploaded_pdf(query: str) -> str:
        """Search the uploaded PDF for information relevant to the user's question."""
        if not query.strip():
            return "Enter a question to search the uploaded PDF."

        documents = retriever.invoke(query)
        if not documents:
            return "No relevant passages were found in the uploaded PDF."

        passages = []
        for document in documents:
            page = document.metadata.get("page")
            page_number = page + 1 if isinstance(page, int) else "unknown"
            source = Path(str(document.metadata.get("source", "uploaded PDF"))).name
            passages.append(
                f"[Source: {source}, page {page_number}]\n{document.page_content}"
            )
        return "\n\n".join(passages)

    return search_uploaded_pdf


@tool
def web_search(query: str) -> str:
    """Search the public web for current information on a topic."""
    if not query.strip():
        return "Enter a topic to search for."
    try:
        results = DDGS(timeout=10).text(query, max_results=5)
    except TimeoutException:
        return "Web search timed out. It may be temporarily unavailable."
    except RatelimitException:
        return "Web search is temporarily rate-limited."
    if not results:
        return "No search results were found."

    return "\n\n".join(
        f"{index}. {result.get('title', 'Result')}\n"
        f"{result.get('body', '')}\n"
        f"Source: {result.get('href', '')}"
        for index, result in enumerate(results, start=1)
    )


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """Calculate two numbers using add, subtract, multiply, or divide."""
    operations = {
        "add": lambda: first_num + second_num,
        "subtract": lambda: first_num - second_num,
        "multiply": lambda: first_num * second_num,
        "divide": lambda: first_num / second_num,
    }
    normalized_operation = operation.strip().lower()
    normalized_operation = {
        "addition": "add",
        "plus": "add",
        "sub": "subtract",
        "subtraction": "subtract",
        "minus": "subtract",
        "mul": "multiply",
        "multiplication": "multiply",
        "times": "multiply",
        "div": "divide",
        "division": "divide",
    }.get(normalized_operation, normalized_operation)
    if normalized_operation not in operations:
        raise ValueError("Choose add, subtract, multiply, or divide.")
    if normalized_operation == "divide" and second_num == 0:
        raise ValueError("Division by zero is not allowed.")
    return {
        "first_num": first_num,
        "second_num": second_num,
        "operation": normalized_operation,
        "result": operations[normalized_operation](),
    }


@tool
def get_stock_price(symbol: str) -> dict:
    """Get a recent stock quote from Yahoo Finance; quotes may be delayed."""
    symbol = symbol.strip().upper()
    if not re.fullmatch(r"[A-Z0-9.^=-]{1,20}", symbol):
        raise ValueError("Enter a valid stock ticker symbol.")

    response = requests.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
        params={"range": "1d", "interval": "1m"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=15,
    )
    response.raise_for_status()
    chart = response.json().get("chart", {})
    if chart.get("error"):
        raise ValueError(chart["error"].get("description", "Quote provider error."))

    result = (chart.get("result") or [None])[0]
    if result is None:
        raise ValueError(f"No quote data found for ticker '{symbol}'.")

    metadata = result.get("meta", {})
    price = metadata.get("regularMarketPrice")
    if price is None:
        closes = result.get("indicators", {}).get("quote", [{}])[0].get("close", [])
        price = next((value for value in reversed(closes) if value is not None), None)
    if price is None:
        raise ValueError(f"No recent price is available for ticker '{symbol}'.")

    return {
        "symbol": metadata.get("symbol", symbol),
        "price": price,
        "currency": metadata.get("currency", "unknown"),
        "exchange": metadata.get("exchangeName", "unknown"),
        "source": "Yahoo Finance; quotes may be delayed.",
    }


def build_graph(
    retriever,
    api_key: str,
    model_name: str = DEFAULT_MODEL,
    model=None,
):
    """Build a LangGraph tool loop for PDF questions and utility tools."""
    llm = model or ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        vertexai=False,
    )
    tools = [web_search, calculator, get_stock_price]
    if retriever is not None:
        tools.insert(0, create_retrieval_tool(retriever))
    llm_with_tools = llm.bind_tools(tools)

    def chat_node(state: ChatState) -> dict[str, list[AnyMessage]]:
        response = llm_with_tools.invoke(
            [
                SystemMessage(
                    content=(
                        "You are a helpful assistant. For questions about the uploaded "
                        "document, use search_uploaded_pdf when available and answer from "
                        "its passages only. Cite the source filename and page numbers "
                        "provided by the tool. If the passages do not contain the answer, "
                        "say so. Use web_search for current public information, "
                        "calculator for arithmetic, and get_stock_price for stock quotes. "
                        "Do not invent tool results or citations."
                    )
                ),
                *state["messages"],
            ]
        )
        return {"messages": [response]}

    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")
    return graph.compile()
