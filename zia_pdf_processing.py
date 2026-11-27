"""Zia ul Islam — PDF extraction, chunking, and ChromaDB knowledge-base storage."""
from __future__ import annotations
from typing import Callable
import uuid
import fitz
import chromadb


def extract_pdf_pages(pdf_bytes: bytes) -> list[tuple[int, str]]:
    """Return (1-based page number, extracted text) for pages with selectable text."""
    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")
    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        pages = []
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append((page_number, text))
        return pages
    finally:
        document.close()


def split_text(text: str, chunk_size: int = 1200, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks without producing empty trailing chunks."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Use chunk_size > overlap >= 0.")
    cleaned = " ".join(text.split())
    chunks, start = [], 0
    while start < len(cleaned):
        chunk = cleaned[start:start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def build_knowledge_base(
    pdf_bytes: bytes,
    embed_function: Callable[[str, str], list[float]],
):
    """Extract, chunk, embed, and store a PDF in an in-memory ChromaDB collection."""
    pages = extract_pdf_pages(pdf_bytes)
    if not pages:
        raise ValueError(
            "No selectable text was found. This version does not include OCR "
            "for scanned/image-only PDFs."
        )

    database = chromadb.Client()
    collection = database.create_collection(name="pdf_" + uuid.uuid4().hex)
    ids, documents, vectors, metadata = [], [], [], []
    index = 0

    for page_number, page_text in pages:
        for chunk in split_text(page_text):
            ids.append(f"chunk_{index}")
            documents.append(chunk)
            vectors.append(embed_function(chunk, "RETRIEVAL_DOCUMENT"))
            metadata.append({"page": page_number})
            index += 1

    if not documents:
        raise ValueError("The PDF did not contain usable text.")
    collection.add(
        ids=ids,
        documents=documents,
        embeddings=vectors,
        metadatas=metadata,
    )
    return collection, len(documents)


if __name__ == "__main__":
    sample = "PDF processing divides a long document into smaller searchable chunks."
    print("Zia module self-test")
    print("Chunks:", split_text(sample, chunk_size=25, overlap=5))
    print("PDF extraction and ChromaDB functions are ready.")
