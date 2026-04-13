from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
) -> list[dict]:
    """
    Divide el texto por páginas en chunks usando RecursiveCharacterTextSplitter.
    Devuelve una lista con:
      - text
      - metadata: {page, chunk_in_page}
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[dict] = []
    for p in pages:
        text = (p.get("text") or "").strip()
        if not text:
            continue
        page_no = int(p.get("page", 0) or 0)
        for idx, chunk in enumerate(splitter.split_text(text)):
            cleaned = chunk.strip()
            if not cleaned:
                continue
            chunks.append(
                {
                    "text": cleaned,
                    "metadata": {"page": page_no, "chunk_in_page": idx},
                }
            )
    return chunks

