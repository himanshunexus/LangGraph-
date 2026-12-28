"""Nexa AI PDF loading and FAISS index helpers."""
from pathlib import Path
from collections.abc import Sequence

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE, DOC_PATHS, INDEX_DIR, K

SAMPLE_DOCS = {
    "company_profile.pdf": "Nexa AI Solutions builds practical, secure artificial intelligence products for business teams. Our services include AI strategy, custom assistants, document intelligence, and workflow automation. We prioritize measurable outcomes, privacy, and human review for consequential decisions. Support is available Monday through Friday, 9:00 AM to 5:00 PM India Standard Time.",
    "company_policies.pdf": "Nexa AI Solutions handles customer information confidentially and uses it only to deliver contracted services. Customers retain ownership of their data. We do not use private customer documents to train shared models. Report security incidents to security@nexa.example. Standard support responds within one business day. Production changes require approval and are recorded in an audit log.",
    "product_pricing.pdf": "Nexa AI Solutions product plans: Starter is ₹9,999 per month for up to 5 users and 10,000 document pages. Growth is ₹29,999 per month for up to 25 users and 100,000 pages. Enterprise pricing is negotiated based on deployment, usage, and support requirements. A one-time implementation package starts at ₹50,000. Prices exclude applicable taxes. Contact sales@nexa.example for a written quote.",
}

def bootstrap_sample_docs(directory: str | Path | None = None) -> tuple[Path, ...]:
    """Create simple, searchable sample PDFs when the Nexa examples are absent."""
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    target = Path(directory) if directory else Path(__file__).resolve().parent / "documents"
    target.mkdir(parents=True, exist_ok=True)
    paths = []
    for filename, body in SAMPLE_DOCS.items():
        path = target / filename
        if not path.exists() or path.stat().st_size == 0:
            pdf = canvas.Canvas(str(path), pagesize=A4)
            pdf.setTitle(filename.removesuffix(".pdf").replace("_", " ").title())
            pdf.setFont("Helvetica-Bold", 16)
            pdf.drawString(54, 790, "Nexa AI Solutions")
            pdf.setFont("Helvetica", 11)
            y = 755
            words = body.split()
            line = ""
            for word in words:
                candidate = f"{line} {word}".strip()
                if len(candidate) > 92:
                    pdf.drawString(54, y, line); y -= 18; line = word
                else:
                    line = candidate
            if line:
                pdf.drawString(54, y, line)
            pdf.save()
        paths.append(path.resolve())
    return tuple(paths)

def load_documents(paths: Sequence[str | Path] = DOC_PATHS) -> list[Document]:
    if not paths:
        raise ValueError("DOC_PATHS is empty. Set it in .env or run `python cli.py --bootstrap-docs`.")
    docs = []
    for raw in paths:
        path = Path(raw).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Nexa AI PDF not found: {path}. Run `python cli.py --bootstrap-docs`.")
        if path.read_bytes()[:5] != b"%PDF-":
            raise ValueError(f"Not a valid PDF header: {path}")
        docs.extend(PyPDFLoader(str(path)).load())
    if not docs:
        raise ValueError("The configured Nexa AI PDFs contained no pages.")
    return docs

def build_index(paths: Sequence[str | Path] = DOC_PATHS, *, index_dir: str | Path = INDEX_DIR, embeddings: Embeddings | None = None) -> FAISS:
    from config import create_embeddings
    chunks = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP).split_documents(load_documents(paths))
    store = FAISS.from_documents(chunks, embeddings or create_embeddings())
    Path(index_dir).mkdir(parents=True, exist_ok=True)
    store.save_local(str(index_dir))
    return store

def load_or_build_retriever(paths: Sequence[str | Path] = DOC_PATHS, *, index_dir: str | Path = INDEX_DIR, embeddings: Embeddings | None = None):
    from config import create_embeddings
    target = Path(index_dir)
    if (target / "index.faiss").exists() and (target / "index.pkl").exists():
        store = FAISS.load_local(str(target), embeddings or create_embeddings(), allow_dangerous_deserialization=True)
    else:
        store = build_index(paths, index_dir=target, embeddings=embeddings)
    return store.as_retriever(search_kwargs={"k": K})
