"""PDF ingestion and local FAISS vector-store helpers."""

from collections.abc import Sequence
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    FAISS_INDEX_DIR,
    K,
    PDF_PATHS,
    create_embeddings,
)


def load_pdf_documents(pdf_paths: Sequence[str | Path]) -> list[Document]:
    """Load pages from explicitly configured PDF files."""
    if not pdf_paths:
        raise ValueError(
            "No PDFs configured. Set PDF_PATHS or pass one or more --pdf arguments."
        )

    documents: list[Document] = []
    for raw_path in pdf_paths:
        path = Path(raw_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"PDF file does not exist: {path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a PDF file, got: {path}")
        documents.extend(PyPDFLoader(str(path)).load())
    if not documents:
        raise ValueError("The configured PDFs contained no readable pages.")
    return documents


def split_documents(
    documents: Sequence[Document],
    *,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    return splitter.split_documents(list(documents))


def build_faiss_index(
    pdf_paths: Sequence[str | Path],
    *,
    index_dir: str | Path = FAISS_INDEX_DIR,
    embeddings: Embeddings | None = None,
) -> FAISS:
    docs = load_pdf_documents(pdf_paths)
    chunks = split_documents(docs)
    if not chunks:
        raise ValueError("No text chunks were created from the configured PDFs.")
    store = FAISS.from_documents(chunks, embeddings or create_embeddings())
    store.save_local(str(Path(index_dir).expanduser()))
    return store


def load_faiss_index(
    *,
    index_dir: str | Path = FAISS_INDEX_DIR,
    embeddings: Embeddings | None = None,
) -> FAISS:
    path = Path(index_dir).expanduser()
    if not (path / "index.faiss").is_file() or not (path / "index.pkl").is_file():
        raise FileNotFoundError(f"No saved FAISS index found at {path}")
    # Only load indexes created locally from trusted sources: FAISS metadata uses pickle.
    return FAISS.load_local(
        str(path),
        embeddings or create_embeddings(),
        allow_dangerous_deserialization=True,
    )


def load_or_build_retriever(
    *,
    pdf_paths: Sequence[str | Path] | None = None,
    data_dir: str | Path | None = None,
    index_dir: str | Path | None = None,
    embeddings: Embeddings | None = None,
    k: int = K,
) -> VectorStoreRetriever:
    resolved_data_dir = Path(data_dir).expanduser() if data_dir else DATA_DIR
    resolved_index_dir = (
        Path(index_dir).expanduser()
        if index_dir
        else FAISS_INDEX_DIR
        if data_dir is None
        else resolved_data_dir / "faiss_index"
    )
    index_path = Path(resolved_index_dir)
    if (index_path / "index.faiss").is_file() and (index_path / "index.pkl").is_file():
        store = load_faiss_index(index_dir=index_path, embeddings=embeddings)
    else:
        paths = tuple(pdf_paths) if pdf_paths is not None else PDF_PATHS
        resolved_data_dir.mkdir(parents=True, exist_ok=True)
        store = build_faiss_index(
            paths,
            index_dir=index_path,
            embeddings=embeddings,
        )
    return store.as_retriever(search_kwargs={"k": k})
