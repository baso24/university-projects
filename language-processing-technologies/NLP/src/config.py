"""Configurazione centrale di percorsi, metadati documentali e modelli."""

from pathlib import Path
from typing import Literal, TypedDict

import torch
from dotenv import find_dotenv, load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv(find_dotenv())

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
CHROMA_DIR: Path = DATA_DIR / "chroma_db"


class DocMetadata(TypedDict):
    """Metadati associati a ciascun documento PDF del registro."""

    source_doc: str
    livello: Literal["magistrale", "triennale", "trasversale"]
    skip_pages: int
    keep_whole: bool


DOC_REGISTRY: dict[str, DocMetadata] = {
    "manifesto_lm.pdf": {
        "source_doc": "manifesto_lm",
        "livello": "magistrale",
        "skip_pages": 5,
        "keep_whole": False,
    },
    "manifesto_lt.pdf": {
        "source_doc": "manifesto_lt",
        "livello": "triennale",
        "skip_pages": 5,
        "keep_whole": False,
    },
    "guida_laurea.pdf": {
        "source_doc": "guida_laurea",
        "livello": "trasversale",
        "skip_pages": 0,
        "keep_whole": True,
    },
}

CHROMA_COLLECTION: str = "unisi_docs"
CHUNK_SIZE: int = 1000
CHUNK_OVERLAP: int = 200
TOP_K_RETRIEVE: int = 15
TOP_N_RERANK: int = 6

FAST_LLM_MODEL: str = "gemini-3.5-flash-lite"
STRONG_LLM_MODEL: str = "gemini-3.8-flash"
EMBEDDING_MODEL: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RERANKER_MODEL: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


def get_device() -> str:
    """Restituisce il dispositivo PyTorch disponibile (mps o cpu)."""
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_fast_llm() -> ChatGoogleGenerativeAI:
    """Inizializza il modello LLM veloce per operazioni leggere."""
    return ChatGoogleGenerativeAI(
        model=FAST_LLM_MODEL,
        max_retries=6,
    )


def get_strong_llm() -> ChatGoogleGenerativeAI:
    """Inizializza il modello LLM principale per la generazione delle risposte."""
    return ChatGoogleGenerativeAI(
        model=STRONG_LLM_MODEL,
        max_retries=6,
    )


def get_embeddings() -> HuggingFaceEmbeddings:
    """Inizializza il modello di embedding multilingua sul dispositivo disponibile."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": get_device()},
    )
