"""Parse PDF and DOCX lease documents into plain text."""
import io
from typing import List

from pypdf import PdfReader
from docx import Document


def parse_document(filename: str, content: bytes) -> str:
    """Parse an uploaded lease document (PDF or DOCX) into plain text.

    Args:
        filename: Original filename to determine the file type.
        content: Raw file bytes.

    Returns:
        Extracted text from the document.

    Raises:
        ValueError: If the file type is unsupported or no text is found.
    """
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

    if ext == "pdf":
        text = _parse_pdf(content)
    elif ext in ("docx", "doc"):
        text = _parse_docx(content)
    else:
        raise ValueError(
            f"Unsupported file type '.{ext}'. Please upload a PDF or Word (.docx) document."
        )

    text = text.strip()
    if not text:
        raise ValueError("No text could be extracted from the document. It may be a scanned image.")

    return text


def _parse_pdf(content: bytes) -> str:
    reader = PdfReader(io.BytesIO(content))
    pages = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        pages.append(page_text)
    return "\n\n".join(pages)


def _parse_docx(content: bytes) -> str:
    doc = Document(io.BytesIO(content))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    # Also extract text from tables, common in lease agreements
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                paragraphs.append(" | ".join(cells))
    return "\n".join(paragraphs)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    """Split document text into overlapping chunks for retrieval.

    Chunks are split on paragraph boundaries where possible to keep
    semantic units intact.

    Args:
        text: Full document text.
        chunk_size: Target character size of each chunk.
        overlap: Number of characters of overlap between adjacent chunks.

    Returns:
        List of text chunks.
    """
    if len(text) <= chunk_size:
        return [text]

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        # If a single paragraph exceeds chunk size, hard-split it
        while len(para) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(para[:chunk_size])
            para = para[chunk_size - overlap :]

        if len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}" if current else para
        else:
            if current:
                chunks.append(current)
            # Carry overlap from the tail of the previous chunk
            current = current[-overlap:] + "\n\n" + para if current else para

    if current:
        chunks.append(current)

    return chunks