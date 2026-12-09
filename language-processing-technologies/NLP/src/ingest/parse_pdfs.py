"""Estrazione e pulizia in formato Markdown dei documenti PDF sorgenti."""

from pathlib import Path
import re

import pymupdf
import pymupdf4llm

from src.config import DOC_REGISTRY, PROCESSED_DIR, RAW_DIR

ISOLATED_PAGE_NUM_RE = re.compile(
    r"^[ \t]*(?:-[ \t]*)?\d+(?:[ \t]*-)?[ \t]*$",
    flags=re.MULTILINE,
)
TRAILING_SPACES_RE = re.compile(r"[ \t]+$", flags=re.MULTILINE)
EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


def clean_markdown(text: str) -> str:
    """Applica una pulizia leggera al testo Markdown estratto da PDF."""
    cleaned = ISOLATED_PAGE_NUM_RE.sub("", text)
    cleaned = TRAILING_SPACES_RE.sub("", cleaned)
    cleaned = EXCESS_NEWLINES_RE.sub("\n\n", cleaned)
    cleaned = cleaned.strip()
    return f"{cleaned}\n"


def parse_pdf(pdf_path: Path, skip_pages: int) -> tuple[str, int, int]:
    """Converte un PDF in Markdown saltando le prime `skip_pages` pagine."""
    with pymupdf.open(pdf_path) as doc:
        total_pages = len(doc)

    pages = list(range(skip_pages, total_pages))
    raw_markdown = pymupdf4llm.to_markdown(str(pdf_path), pages=pages)
    return clean_markdown(raw_markdown), len(pages), total_pages


if __name__ == "__main__":
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for filename, meta in DOC_REGISTRY.items():

        pdf_path = RAW_DIR / filename
        cleaned_md, extracted_pages, total_pages = parse_pdf(
            pdf_path=pdf_path,
            skip_pages=meta["skip_pages"],
        )

        output_path = PROCESSED_DIR / f"{meta['source_doc']}.md"
        output_path.write_text(cleaned_md, encoding="utf-8")

        print(
            f"[OK] {filename} | pagine estratte: {extracted_pages}/{total_pages} "
            f"| caratteri: {len(cleaned_md)} | salvato in: {output_path}"
        )
