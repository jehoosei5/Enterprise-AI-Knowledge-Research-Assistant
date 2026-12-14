"""Split cleaned pages into chunks and remember each chunk's page and section."""

import re
from bisect import bisect_right

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, TextSplitter

from app.core.config import Settings

MIN_CHUNK_CHARS = 20
MAX_HEADING_CHARS = 120

# Each pattern must capture the heading text in a group named "t". Tune these after you have
# looked at real chunks from your documents.
HEADING_PATTERNS = [
    re.compile(r"^#{1,6}\s+(?P<t>.+)$"),  # markdown, and what the DOCX loader produces
    re.compile(r"^(?P<t>(?:PART|CHAPTER|SCHEDULE)\s+\S+.*)$"),  # PART ONE, CHAPTER 3, ...
    re.compile(r"^(?P<t>\d{1,3}\.\s+[A-Z][^\n.]{2,80})$"),  # "12. Preparation of the budget"
]


def make_splitter(settings: Settings) -> TextSplitter:
    """Token-aware splitter. Needs tiktoken to download its vocabulary the first time."""
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",  # the tokenizer used by text-embedding-3-small
        chunk_size=settings.chunk_size_tokens,
        chunk_overlap=settings.chunk_overlap_tokens,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def _join_pages(pages: list[Document]) -> tuple[str, list[tuple[int, int | None]]]:
    """One long text, plus where each page starts inside it."""
    starts: list[tuple[int, int | None]] = []
    position = 0
    for page in pages:
        starts.append((position, page.metadata.get("page")))
        position += len(page.page_content) + 2  # the "\n\n" between pages
    return "\n\n".join(page.page_content for page in pages), starts


def find_headings(text: str) -> list[tuple[int, str]]:
    headings: list[tuple[int, str]] = []
    offset = 0
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped and len(stripped) <= MAX_HEADING_CHARS:
            for pattern in HEADING_PATTERNS:
                match = pattern.match(stripped)
                if match:
                    headings.append((offset, match.group("t").strip()))
                    break
        offset += len(line) + 1
    return headings


def chunk_pages(pages: list[Document], splitter: TextSplitter) -> list[Document]:
    """Chunks carry metadata: chunk_index, page (where the chunk starts) and section."""
    if not pages:
        return []
    text, page_starts = _join_pages(pages)
    headings = find_headings(text)
    page_offsets = [offset for offset, _ in page_starts]
    heading_offsets = [offset for offset, _ in headings]

    chunks: list[Document] = []
    last_start = 0
    for piece in splitter.create_documents([text]):
        if len(piece.page_content.strip()) < MIN_CHUNK_CHARS:
            continue
        start = piece.metadata.get("start_index", -1)
        if start < 0:
            start = last_start
        last_start = start

        page_index = max(bisect_right(page_offsets, start) - 1, 0)
        heading_index = bisect_right(heading_offsets, start) - 1
        chunks.append(
            Document(
                page_content=piece.page_content,
                metadata={
                    "chunk_index": len(chunks),
                    "page": page_starts[page_index][1],
                    "section": headings[heading_index][1] if heading_index >= 0 else None,
                },
            )
        )
    return chunks