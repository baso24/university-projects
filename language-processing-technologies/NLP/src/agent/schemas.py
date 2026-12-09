"""Schemi Pydantic e definizione dello stato LangGraph per l'agente RAG."""

from typing import Annotated, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class RouteQuery(BaseModel):
    """Output strutturato per instradare la domanda e riscriverla in forma autonoma."""

    target_docs: list[Literal["manifesto_lm", "manifesto_lt", "guida_laurea"]] = Field(
        description=(
            "Elenco dei documenti ufficiali da interrogare per rispondere alla domanda "
            "(manifesto_lm, manifesto_lt, guida_laurea)."
        )
    )
    standalone_query: str = Field(
        description=(
            "Domanda dell'utente riformulata in forma autonoma e chiara per il recupero "
            "documentale, risolvendo eventuali riferimenti al contesto conversazionale."
        )
    )


class GradeResult(BaseModel):
    """Output strutturato per valutare la pertinenza dei documenti recuperati."""

    relevant: Literal["yes", "no"] = Field(
        description="Indica se i documenti recuperati sono pertinenti alla domanda ('yes' o 'no')."
    )
    reason: str = Field(
        description="Breve motivazione della valutazione di pertinenza dei documenti recuperati."
    )


class AgentState(TypedDict):
    """Stato condiviso passato tra i nodi LangGraph dell'agente."""

    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    standalone_query: str
    search_query: str
    target_docs: list[str]
    retrieved_docs: list[Document]
    relevant: bool
    retry_count: int
    generation: str
