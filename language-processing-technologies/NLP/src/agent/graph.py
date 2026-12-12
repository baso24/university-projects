from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.agent.nodes import (
    generate_answer,
    grade_chunks,
    retrieve_and_rerank,
    rewrite_query,
    route_query,
)
from src.agent.schemas import AgentState

MAX_RETRIES: int = 1 # numero di tentativi di query rewriting

# true se decide di generare la risposta finale, false altrimenti
# genero la risposta fnale solo se i documenti sono rilevanti o se ho superato il numero di tentativi di query rewriting
def decide_to_generate(state: AgentState) -> bool:
    if state["relevant"] or state["retry_count"] >= MAX_RETRIES:
        return True
    return False

workflow = StateGraph(AgentState)

workflow.add_node("route_query", route_query)
workflow.add_node("retrieve_and_rerank", retrieve_and_rerank)
workflow.add_node("grade_chunks", grade_chunks)
workflow.add_node("rewrite_query", rewrite_query)
workflow.add_node("generate_answer", generate_answer)

workflow.add_edge(START, "route_query")
workflow.add_edge("route_query", "retrieve_and_rerank")
workflow.add_edge("retrieve_and_rerank", "grade_chunks")
workflow.add_conditional_edges(
    "grade_chunks",
    decide_to_generate,
    {
        True: "generate_answer",
        False: "rewrite_query",
    },
)
workflow.add_edge("rewrite_query", "retrieve_and_rerank")
workflow.add_edge("generate_answer", END)

app = workflow.compile(checkpointer=MemorySaver())
