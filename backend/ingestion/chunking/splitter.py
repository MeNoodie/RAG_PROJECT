from typing import List
import logfire
from docx import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter


def chunk_text(
    text: str,
    chunk_size: int = 1500,
    chunk_overlap: int = 100,
    separators: list[str] | None = None,
) -> List[str]:
    """Split text into recursively chunked pieces suitable for vector storage."""
    with logfire.span("Chunking text of size", text_length=len(text)):
        if not text.strip():
            return []

        if separators is None:
            separators = ["\n\n", "\n", "[TABLE]", "[/TABLE]", "[SHEET:", ". ", " ", ""]

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            length_function=len,
            add_start_index=True,
        )

        documents = splitter.split_documents([Document(page_content=text)])
        chunks = [doc.page_content for doc in documents if doc.page_content and doc.page_content.strip()]

        logfire.info(f"✅ Generated {len(chunks)} chunks")
        return chunks
