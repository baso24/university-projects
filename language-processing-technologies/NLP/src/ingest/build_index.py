# Suddivisione in chunk dei documenti Markdown e creazione dell'indice Chroma.

from pathlib import Path
import shutil

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from src.config import (
    CHROMA_COLLECTION,
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DOC_REGISTRY,
    DocMetadata,
    PROCESSED_DIR,
    get_embeddings,
)


# Compone il titolo della sezione dai metadati Markdown o usa il fallback
def build_section_title(metadata: dict[str, object], fallback: str) -> str:
    parts: list[str] = []
    for key in ("sezione", "sottosezione"):
        value = metadata.get(key)
        if isinstance(value, str):
            cleaned = value.replace("**", "").strip() # rimuovo gli asterischi del markdown
            if cleaned:
                parts.append(cleaned)
    if parts:
        return " - ".join(parts)
    return fallback


# Divide un documento Markdown in chunk preservando i metadati
def chunk_document(text: str, meta: DocMetadata) -> list[Document]:
    # splitter del testo
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    # titolo fisso e no header per guida_laurea
    if meta["source_doc"] == "guida_laurea":
        chunks: list[Document] = []
        for chunk_text in text_splitter.split_text(text):
            chunks.append(
                Document(
                    page_content=chunk_text,
                    metadata={
                        "source_doc": meta["source_doc"],
                        "livello": meta["livello"],
                        "sezione_titolo": "Procedura domanda di laurea online",
                    },
                )
            )
        return chunks

    # splitter degli header per i manifesti
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "sezione"), ("##", "sottosezione")]
    )

    header_chunks = header_splitter.split_text(text) # split per sezioni e sottosezioni
    raw_chunks = text_splitter.split_documents(header_chunks) # split in chunk

    chunks: list[Document] = []
    for chunk in raw_chunks:
        section_title = build_section_title(chunk.metadata, meta["source_doc"])
        chunks.append(
            Document(
                page_content=chunk.page_content,
                metadata={
                    "source_doc": meta["source_doc"],
                    "livello": meta["livello"],
                    "sezione_titolo": section_title,
                },
            )
        )
    return chunks


if __name__ == "__main__":
    all_chunks: list[Document] = []
    counts: list[tuple[str, int]] = []

    for pdf_name, meta in DOC_REGISTRY.items():
        md_path: Path = PROCESSED_DIR / f"{meta['source_doc']}.md"
        text = md_path.read_text(encoding="utf-8")
        doc_chunks = chunk_document(text, meta) # chunk del documento .md
        all_chunks.extend(doc_chunks) # aggiungo tutti i chunk
        counts.append((md_path.name, len(doc_chunks))) # conto i chunk per ogni documento

    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)

    # creo il database vettoriale Chroma
    Chroma.from_documents(
        documents=all_chunks,
        embedding=get_embeddings(), # embedding dei chunk con Bi-Encoder
        collection_name=CHROMA_COLLECTION,
        persist_directory=str(CHROMA_DIR),
    )

    print("Indicizzazione completata:")
    for filename, count in counts:
        print(f"- {filename}: {count} chunk")
    print(f"Totale indicizzato: {len(all_chunks)} chunk")
