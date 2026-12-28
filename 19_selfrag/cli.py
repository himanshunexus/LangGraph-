"""Command line entry point for Nexa AI Self-RAG."""
import argparse
from config import DOC_PATHS
from graph import run_self_rag
from ingestion import bootstrap_sample_docs

def main():
    parser = argparse.ArgumentParser(description="Run Nexa AI's reflective PDF assistant.")
    parser.add_argument("--question", help="Question to answer")
    parser.add_argument("--bootstrap-docs", action="store_true", help="Create the three sample Nexa AI PDFs if missing")
    parser.add_argument("--web-fallback", action="store_true", help="Enable optional Tavily fallback after the reflection retry cap")
    args = parser.parse_args()
    if args.bootstrap_docs:
        for path in bootstrap_sample_docs(): print(f"Ready: {path}")
        if not args.question: return
    if not args.question: parser.error("--question is required unless using --bootstrap-docs alone")
    missing = [str(p) for p in DOC_PATHS if not p.is_file()]
    if missing and not args.bootstrap_docs: parser.error("Missing DOC_PATHS files: " + ", ".join(missing) + ". Run with --bootstrap-docs.")
    result = run_self_rag(args.question, web_fallback=args.web_fallback)
    print(f"Answer: {result.get('answer', '')}\nSupport: {result.get('is_sup', 'not checked')}\nUsefulness: {result.get('is_use', 'not checked')}\nRetries: {result.get('rewrite_tries', 0)}")

if __name__ == "__main__": main()
