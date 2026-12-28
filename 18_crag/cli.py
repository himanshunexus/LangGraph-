"""CLI demo for textbook-grounded and current/out-of-domain questions."""

import argparse
from pathlib import Path

from config import PDF_PATHS
from graph import run_crag

DEMO_QUESTIONS = (
    "According to the indexed ML book, what is gradient descent?",
    "What are the latest developments in AI regulation this month?",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Corrective RAG over PDF files.")
    parser.add_argument(
        "--pdf",
        action="append",
        type=Path,
        help="PDF to index; repeat for multiple files. Defaults to PDF_PATHS.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Directory for the saved FAISS index.",
    )
    parser.add_argument(
        "--question",
        action="append",
        help="Question to ask; repeat to run multiple questions.",
    )
    args = parser.parse_args()

    if not args.pdf and not PDF_PATHS:
        parser.error(
            "No PDFs configured. Set PDF_PATHS in 18_crag/.env or pass one "
            "or more --pdf arguments. You can run `python scripts/download_pdfs.py` "
            "to download sample papers."
        )

    for question in args.question or DEMO_QUESTIONS:
        result = run_crag(
            question,
            pdf_paths=args.pdf,
            data_dir=args.data_dir,
        )
        print(f"\nQuestion: {question}")
        print(f"Verdict: {result.get('verdict', 'unavailable')}")
        print(f"Rewritten web query: {result.get('web_query') or '(not needed)'}")
        print("Kept evidence strips:")
        for strip in result.get("kept_strips", []):
            source = strip.metadata.get("source") or strip.metadata.get("file_path")
            print(f"  - [{source or 'source unavailable'}] {strip.page_content}")
        print(f"Answer: {result['answer']}")


if __name__ == "__main__":
    main()
