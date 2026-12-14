"""Turn a file into a list of LangChain Documents, one per page (PDF) or one for the whole file."""

import logging
from pathlib import Path

import docx
from langchain_core.documents import Document
from pypdf import PdfReader

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".md", ".txt"}


def load_pages(path: Path) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".docx":
        return _load_docx(path)
    if suffix in {".md", ".txt"}:
        text = path.read_text(encoding="utf-8", errors="replace")
        return [Document(page_content=text, metadata={"page": None})]
    raise ValueError(f"Unsupported file type: {suffix}")


def _load_pdf(path: Path) -> list[Document]:
    reader = PdfReader(str(path))
    pages = [
        Document(page_content=page.extract_text() or "", metadata={"page": number})
        for number, page in enumerate(reader.pages, start=1)  # 1-based for citations
    ]
    sparse = sum(1 for page in pages if len(page.page_content.strip()) < 50)
    if pages and sparse / len(pages) > 0.5:
        logger.warning(
            "%s: %d of %d pages have almost no text. Is it a scanned PDF?",
            path.name,
            sparse,
            len(pages),
        )
    return pages


def _load_docx(path: Path) -> list[Document]:
    """Word has no fixed pages, so headings become markdown-style lines the chunker can see."""
    lines: list[str] = []
    for paragraph in docx.Document(str(path)).paragraphs:
        text = paragraph.text.strip()
        style = paragraph.style.name if paragraph.style is not None else ""
        if text and style and style.startswith("Heading"):
            last = style.split()[-1]
            level = int(last) if last.isdigit() else 1
            lines.append(f"{'#' * level} {text}")
        else:
            lines.append(text)
    return [Document(page_content="\n".join(lines), metadata={"page": None})]