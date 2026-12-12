# Schemi Pydantic e definizione dello stato LangGraph per l'agente RAG.

from typing import Annotated, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


# Output strutturato per instradare la domanda e riscriverla in forma autonoma
# Usato dal ROUTER_NODE (il primo nodo del grafo)
# Ritorna i documenti che ritiene pertinenti e la query riscritta
class RouteQuery(BaseModel):
    target_docs: list[Literal["manifesto_lm", "manifesto_lt", "guida_laurea"]] = Field(
        description=(
            "Elenco dei documenti ufficiali da interrogare per rispondere alla domanda "
            "(manifesto_lm, manifesto_lt, guida_laurea)."
        )
    )
    user_query: str = Field(
        description=(
            "Domanda dell'utente riformulata in forma autonoma e chiara per il recupero "
            "documentale, risolvendo eventuali riferimenti al contesto conversazionale."
        )
    )


# Output strutturato per valutare la pertinenza dei chunk recuperati
# Usato dal GRADER_NODE (il nodo centrale del grafo)
# Ritorna yes o no in base al grado di pertinenza dei top-n chunk recuperati con la user_query
class GradeResult(BaseModel):
    relevant: Literal["yes", "no"] = Field(
        description="Indica se i chunk recuperati sono pertinenti alla domanda ('yes' o 'no')."
    )
    reason: str = Field(
        description="Breve motivazione della valutazione di pertinenza dei chunk recuperati."
    )


# Stato condiviso passato tra i nodi LangGraph
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user_query: str
    search_query: str
    target_docs: list[str]
    retrieved_chunks: list[Document]
    relevant: bool
    retry_count: int
    generation: str
