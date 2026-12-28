"""Download and validate a few public arXiv papers for the CRAG demo."""

from __future__ import annotations

from pathlib import Path
import re
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
PAPERS = (
    (
        "1706.03762",
        "attention_is_all_you_need.pdf",
        "Attention Is All You Need",
    ),
    (
        "2005.11401",
        "retrieval_augmented_generation.pdf",
        "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
    ),
    (
        "1810.04805",
        "bert_pretraining.pdf",
        "BERT: Pre-training of Deep Bidirectional Transformers",
    ),
)


def download_pdf(arxiv_id: str, destination: Path) -> bool:
    """Try arXiv's primary and export hosts, validating before saving."""
    urls = (
        f"https://arxiv.org/pdf/{arxiv_id}.pdf",
        f"https://export.arxiv.org/pdf/{arxiv_id}.pdf",
    )
    for position, url in enumerate(urls):
        if position:
            print(f"  Primary URL failed; trying fallback: {url}")
        try:
            request = Request(
                url,
                headers={"User-Agent": "18-crag-sample-pdf-bootstrapper/1.0"},
            )
            with urlopen(request, timeout=45) as response:
                content = response.read()
            if not content:
                raise ValueError("downloaded file is empty")
            if not content.startswith(b"%PDF-"):
                raise ValueError("response does not start with a %PDF- header")
            destination.write_bytes(content)
            print(f"  Validated PDF ({len(content):,} bytes): {destination}")
            return True
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
            message = f"{type(error).__name__}: {error}"
            print(f"  Could not download from {url}: {message}")

    print(
        f"ERROR: Could not download arXiv:{arxiv_id}. Check network access and "
        "try again; PDF_PATHS was not updated."
    )
    return False


def update_pdf_paths(paths: list[Path]) -> None:
    """Set PDF_PATHS while preserving every other local .env entry."""
    env_path = PROJECT_DIR / ".env"
    existing = env_path.read_text(encoding="utf-8") if env_path.exists() else ""
    lines = existing.splitlines()
    values: list[str] = []
    for path in paths:
        try:
            values.append(path.resolve().relative_to(PROJECT_DIR).as_posix())
        except ValueError:
            values.append(str(path.resolve()))
    setting = f"PDF_PATHS={','.join(values)}"

    for index, line in enumerate(lines):
        if re.match(r"^\s*(?:export\s+)?PDF_PATHS\s*=", line):
            prefix = "export " if line.lstrip().startswith("export ") else ""
            lines[index] = prefix + setting
            break
    else:
        if lines and lines[-1].strip():
            lines.append("")
        lines.append(setting)

    env_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"Updated {env_path} with {len(paths)} validated PDF paths.")


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    failed = False
    for arxiv_id, filename, title in PAPERS:
        destination = DATA_DIR / filename
        print(f"Downloading {title} (arXiv:{arxiv_id})...")
        if download_pdf(arxiv_id, destination):
            downloaded.append(destination)
        else:
            failed = True

    if failed:
        print(
            "One or more downloads failed. Successful files remain in data/, "
            "but .env was left unchanged so it does not point at a partial set."
        )
        return 1
    update_pdf_paths(downloaded)
    return 0


if __name__ == "__main__":
    sys.exit(main())
