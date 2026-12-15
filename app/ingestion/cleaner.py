"""Remove repeated headers and footers, fix hyphenation, tidy whitespace."""

import logging
import re
from collections import Counter
import unicodedata
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

MIN_PAGES_FOR_REPEAT_DETECTION = 5
MAX_BOILERPLATE_LINE_LENGTH = 120
# Table-of-contents lines
TOC_LINE = re.compile(r"\.{4,}\s*\d*\s*$")


def _normalise(line: str) -> str:
    """Make 'Page 12' and 'Page 13' compare equal."""
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", line.strip().lower()))


def find_repeated_lines(pages: list[Document], threshold: float = 0.4) -> set[str]:
    """Lines (numbers ignored) that appear on at least `threshold` of the pages."""
    if len(pages) < MIN_PAGES_FOR_REPEAT_DETECTION:
        return set()
    counts: Counter[str] = Counter()
    for page in pages:
        lines = {_normalise(line) for line in page.page_content.splitlines() if line.strip()}
        counts.update(lines)
    return {
        line
        for line, count in counts.items()
        if count / len(pages) >= threshold and len(line) <= MAX_BOILERPLATE_LINE_LENGTH
    }


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)  # ligatures: ﬂ -> fl, ﬀ -> ff
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # manage-\nment -> management
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_pages(pages: list[Document], threshold: float = 0.4) -> list[Document]:
    repeated = find_repeated_lines(pages, threshold)
    if repeated:
        sample = sorted(repeated)[:8]
        logger.info("removing %d repeated header/footer lines, e.g. %s", len(repeated), sample)

    cleaned: list[Document] = []
    for page in pages:
        kept = [line for line in page.page_content.splitlines() if _normalise(line) not in repeated and not TOC_LINE.search(line)]
        text = clean_text("\n".join(kept))
        if text:
            cleaned.append(Document(page_content=text, metadata=dict(page.metadata)))
    return cleaned