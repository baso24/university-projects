"""Definizione e compilazione del grafo LangGraph dell'agente RAG."""

from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.agent.nodes import (
    generate_answer,
    grade_documents,
    retrieve_and_rerank,
    rewrite_query,
    route_query,
)
from src.agent.schemas import AgentState

MAX_RETRIES: int = 2

def decide_to_generate(
    state: AgentState,
) -> Literal["generate_answer", "rewrite_query"]:
    """Decide se procedere alla generazione della risposta o riscrivere la query."""
    if state["relevant"] or state["retry_count"] >= MAX_RETRIES:
        return "generate_answer"
    return "rewrite_query"

workflow = StateGraph(AgentState)

workflow.add_node("route_query", route_query)
workflow.add_node("retrieve_and_rerank", retrieve_and_rerank)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("rewrite_query", rewrite_query)
workflow.add_node("generate_answer", generate_answer)

workflow.add_edge(START, "route_query")
workflow.add_edge("route_query", "retrieve_and_rerank")
workflow.add_edge("retrieve_and_rerank", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "generate_answer": "generate_answer",
        "rewrite_query": "rewrite_query",
    },
)
workflow.add_edge("rewrite_query", "retrieve_and_rerank")
workflow.add_edge("generate_answer", END)

app = workflow.compile(checkpointer=MemorySaver())
