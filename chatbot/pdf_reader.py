"""Read and split the college PDF into page-aware text chunks."""

import logging
import re
from pathlib import Path
from typing_extensions import TypedDict

from pypdf import PdfReader

from chatbot.retrieval_config import CHUNK_OVERLAP, CHUNK_SIZE


logger = logging.getLogger(__name__)

SECTION_HEADING = re.compile(r"(?m)^[ \t]*PIIS:[^\r\n]*")


class PDFChunk(TypedDict):
    text: str
    page: int


def _split_long_paragraph(paragraph: str, page_number: int) -> list[PDFChunk]:
    chunks: list[PDFChunk] = []
    start = 0

    while start < len(paragraph):
        end = min(start + CHUNK_SIZE, len(paragraph))
        if end < len(paragraph):
            boundary = paragraph.rfind(" ", start + CHUNK_SIZE // 2, end)
            if boundary > start:
                end = boundary

        text = paragraph[start:end].strip()
        if text:
            chunks.append({"text": text, "page": page_number})
        if end == len(paragraph):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)

    return chunks


def _chunk_page(page_text: str, page_number: int) -> list[PDFChunk]:
    paragraphs = [
        re.sub(r"\s+", " ", paragraph).strip()
        for paragraph in re.split(r"\n\s*\n", page_text)
        if paragraph.strip()
    ]
    chunks: list[PDFChunk] = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > CHUNK_SIZE:
            if current:
                chunks.append({"text": current, "page": page_number})
                current = ""
            chunks.extend(_split_long_paragraph(paragraph, page_number))
            continue

        combined = f"{current}\n\n{paragraph}" if current else paragraph
        if len(combined) <= CHUNK_SIZE:
            current = combined
            continue

        if current:
            chunks.append({"text": current, "page": page_number})
            overlap = current[-CHUNK_OVERLAP:].strip()
            current = f"{overlap}\n\n{paragraph}" if overlap else paragraph
        else:
            current = paragraph

        if len(current) > CHUNK_SIZE:
            chunks.extend(_split_long_paragraph(current, page_number))
            current = ""

    if current:
        chunks.append({"text": current, "page": page_number})
    return chunks


def _chunk_page_by_section(page_text: str, page_number: int) -> list[PDFChunk]:
    headings = list(SECTION_HEADING.finditer(page_text))
    if not headings:
        return _chunk_page(page_text, page_number)

    chunks: list[PDFChunk] = []
    prefix = page_text[:headings[0].start()].strip()
    if prefix:
        chunks.extend(_chunk_page(prefix, page_number))

    for index, heading in enumerate(headings):
        end = (
            headings[index + 1].start()
            if index + 1 < len(headings)
            else len(page_text)
        )
        section_text = page_text[heading.start():end].strip()
        chunks.extend(_chunk_page(section_text, page_number))

    return chunks


def extract_pdf_chunks(pdf_path: str | Path) -> list[PDFChunk]:
    """Extract PDF text page by page and return overlapping text chunks."""
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        logger.warning("College PDF is missing: %s", pdf_path.name)
        return []

    chunks: list[PDFChunk] = []
    try:
        reader = PdfReader(str(pdf_path))
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text() or ""
            except Exception:
                logger.exception("Could not extract text from PDF page %s.", page_number)
                continue
            chunks.extend(_chunk_page_by_section(page_text, page_number))
    except Exception:
        logger.exception("Could not read the college PDF.")
        return []

    return chunks