from __future__ import annotations

from io import BytesIO

from pypdf import PdfReader


def extract_pdf_pages(pdf_bytes: bytes) -> list[dict]:
    """
    Devuelve una lista de páginas con:
      - page: número de página (1-based)
      - text: texto extraído y limpiado
    """
    reader = PdfReader(BytesIO(pdf_bytes))
    pages: list[dict] = []
    for page_index, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = " ".join(raw_text.split()).strip()
        pages.append({"page": page_index, "text": cleaned})
    return pages


def pdf_stats(pages: list[dict]) -> dict:
    total_chars = sum(len(p.get("text", "")) for p in pages)
    non_empty_pages = sum(1 for p in pages if p.get("text"))
    return {
        "pages_total": len(pages),
        "pages_with_text": non_empty_pages,
        "chars_total": total_chars,
    }

