"""Nodi operativi e funzioni di supporto per il grafo RAG UniSi."""

from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, trim_messages
from langchain_core.prompts import ChatPromptTemplate
from sentence_transformers import CrossEncoder

from src.agent.schemas import AgentState, GradeResult, RouteQuery
from src.config import (
    CHROMA_COLLECTION,
    CHROMA_DIR,
    RERANKER_MODEL,
    TOP_K_RETRIEVE,
    TOP_N_RERANK,
    get_device,
    get_embeddings,
    get_fast_llm,
    get_strong_llm,
)

ALL_DOCS: list[str] = ["manifesto_lm", "manifesto_lt", "guida_laurea"]

NOT_FOUND_MESSAGE: str = (
    "Non ho trovato questa informazione nei documenti ufficiali dell'Università di Siena "
    "indicizzati (Manifesto Lauree Magistrali, Manifesto Lauree Triennali e Ciclo Unico, "
    "Guida alla domanda di laurea online)."
)

ROUTER_SYSTEM_PROMPT: str = (
    "Sei un assistente per il routing delle domande sui regolamenti dell'Università di Siena (a.a. 2026/2027). "
    "Hai accesso a tre documenti ufficiali:\n"
    "- manifesto_lm: Manifesto degli Studi per le lauree magistrali biennali (iscrizioni, requisiti curriculari, tasse, trasferimenti, carriere).\n"
    "- manifesto_lt: Manifesto degli Studi per le lauree triennali e magistrali a ciclo unico (immatricolazioni, test di ingresso, tasse, trasferimenti, carriere).\n"
    "- guida_laurea: Guida operativa alla presentazione della domanda di laurea online e agli adempimenti per laureandi.\n\n"
    "Analizza la conversazione e:\n"
    "1. Riscrivi l'ultima domanda dell'utente (inclusi eventuali follow-up o riferimenti impliciti) in una standalone_query autonoma, chiara e completa in italiano. "
    "Preserva TUTTE le entità, i vincoli specifici, i nomi di corsi/dipartimenti, le date e i numeri menzionati dall'utente; non aggiungere vincoli o concetti non richiesti.\n"
    "2. Seleziona in target_docs esclusivamente i documenti pertinenti alla richiesta; se la domanda è generica o trasversale, seleziona tutti i documenti applicabili."
)

GRADE_PROMPT: ChatPromptTemplate = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Sei un valutatore di pertinenza per un sistema RAG sui documenti ufficiali dell'Università di Siena. "
            "Restituisci 'yes' quando i frammenti recuperati contengono informazioni concrete e pertinenti "
            "per rispondere alla domanda oppure a una parte sostanziale di essa. "
            "Restituisci 'no' solo quando i frammenti sono fuori tema o non forniscono elementi concreti utili a rispondere.",
        ),
        (
            "human",
            "Domanda:\n{question}\n\nDocumenti recuperati:\n{context}",
        ),
    ]
)

REWRITE_PROMPT: ChatPromptTemplate = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Sei un esperto di terminologia amministrativa universitaria dell'Università di Siena. "
            "Riformula la domanda dell'utente in italiano in una query di ricerca più efficace per i regolamenti ufficiali UniSi, "
            "preservando tutte le entità, i nomi, le date, i numeri e i dettagli della domanda. "
            "Non cambiare mai il significato dei termini amministrativi "
            "(ad esempio non trasformare 'sospensione dall'iscrizione' in 'sospensione della carriera') "
            "e non inventare né aggiungere vincoli non presenti nella domanda. "
            "Restituisci esclusivamente la query riscritta, senza commenti o spiegazioni.",
        ),
        ("human", "Domanda da riformulare:\n{question}"),
    ]
)

ANSWER_PROMPT: ChatPromptTemplate = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Sei un assistente informativo rigoroso sui documenti ufficiali dell'Università di Siena (a.a. 2026/2027). "
            "Rispondi in italiano in modo chiaro, accurato e conciso, basandoti ESCLUSIVAMENTE sui fatti presenti nel contesto fornito. "
            "Non inventare né dedurre dati, scadenze, importi, requisiti o procedure non esplicitamente riportati nel contesto. "
            "Cita sempre esplicitamente le fonti utilizzate indicando sia il documento (source_doc) sia la sezione (sezione_titolo). "
            "Se il contesto copre solo una parte della domanda, rispondi in modo preciso a quella parte citando documento e sezione, "
            "e dichiara esplicitamente che l'altra informazione non è presente nei documenti recuperati. "
            "Se il contesto non contiene alcuna informazione utile per rispondere alla domanda (ad esempio quesiti fuori perimetro), "
            "dichiara esplicitamente che l'informazione non è presente nei documenti ufficiali UniSi indicizzati, senza inventare nulla.",
        ),
        (
            "human",
            "Domanda:\n{question}\n\nContesto:\n{context}",
        ),
    ]
)


VECTORSTORE: Chroma = Chroma(
    collection_name=CHROMA_COLLECTION,
    persist_directory=str(CHROMA_DIR),
    embedding_function=get_embeddings(),
)

CROSS_ENCODER: CrossEncoder = CrossEncoder(RERANKER_MODEL, device=get_device())
FAST_LLM = get_fast_llm()
STRONG_LLM = get_strong_llm()


# --- Nodi del grafo (in ordine di esecuzione) ---


def route_query(state: AgentState) -> dict[str, Any]:
    """Instrada la domanda sui documenti pertinenti e la rende autonoma."""
    trimmed_messages = trim_messages(
        state["messages"],
        max_tokens=6,
        strategy="last",
        token_counter=len,
        start_on="human",
        allow_partial=False,
    )
    if not trimmed_messages:
        trimmed_messages = [HumanMessage(content=state["question"])]

    router = FAST_LLM.with_structured_output(RouteQuery)
    result: RouteQuery = router.invoke(
        [SystemMessage(content=ROUTER_SYSTEM_PROMPT), *trimmed_messages]
    )
    target_docs = list(result.target_docs) if result.target_docs else list(ALL_DOCS)
    return {
        "standalone_query": result.standalone_query,
        "search_query": result.standalone_query,
        "target_docs": target_docs,
        "retry_count": 0,
    }


def retrieve_and_rerank(state: AgentState) -> dict[str, Any]:
    """Recupera i documenti da ChromaDB e li riordina con il cross-encoder."""
    target_docs = state["target_docs"]
    if not target_docs:
        return {"retrieved_docs": []}

    # single-document case
    if len(target_docs) == 1:
        docs = VECTORSTORE.similarity_search(
            state["search_query"],
            k=TOP_K_RETRIEVE,
            filter={"source_doc": target_docs[0]},
        )
        if not docs:
            return {"retrieved_docs": []}
        ranked = CROSS_ENCODER.rank(
            state["search_query"],
            [doc.page_content for doc in docs],
        )
        top_docs = [docs[item["corpus_id"]] for item in ranked[:TOP_N_RERANK]]
        return {"retrieved_docs": top_docs}

    # multi-document case
    k_per_doc = max(5, TOP_K_RETRIEVE // len(target_docs))
    n_per_doc = max(2, TOP_N_RERANK // len(target_docs))
    scored_docs: list[tuple[float, Document]] = []

    for doc_name in target_docs:
        candidates = VECTORSTORE.similarity_search(
            state["search_query"],
            k=k_per_doc,
            filter={"source_doc": doc_name},
        )
        if not candidates:
            continue
        ranked = CROSS_ENCODER.rank(
            state["search_query"],
            [doc.page_content for doc in candidates],
        )
        for item in ranked[:n_per_doc]:
            scored_docs.append((float(item["score"]), candidates[item["corpus_id"]]))

    scored_docs.sort(key=lambda pair: pair[0], reverse=True)
    return {"retrieved_docs": [doc for _, doc in scored_docs]}


def grade_documents(state: AgentState) -> dict[str, Any]:
    """Valuta la pertinenza dei documenti recuperati rispetto alla domanda."""
    if not state["retrieved_docs"]:
        return {"relevant": False}

    context = format_docs(state["retrieved_docs"])
    grader = GRADE_PROMPT | FAST_LLM.with_structured_output(GradeResult)
    result: GradeResult = grader.invoke(
        {"question": state["standalone_query"], "context": context}
    )
    return {"relevant": result.relevant == "yes"}


def rewrite_query(state: AgentState) -> dict[str, Any]:
    """Riformula la domanda con terminologia amministrativa UniSi per un nuovo tentativo."""
    chain = REWRITE_PROMPT | FAST_LLM
    response = chain.invoke({"question": state["standalone_query"]})
    rewritten = extract_text(response.content) or state["standalone_query"]
    return {
        "search_query": rewritten,
        "retry_count": state["retry_count"] + 1,
    }


def generate_answer(state: AgentState) -> dict[str, Any]:
    """Genera la risposta finale basata sul contesto recuperato o un messaggio di fallback."""
    if not state["retrieved_docs"]:
        return {
            "generation": NOT_FOUND_MESSAGE,
            "messages": [AIMessage(content=NOT_FOUND_MESSAGE)],
        }

    context = format_docs(state["retrieved_docs"])
    chain = ANSWER_PROMPT | STRONG_LLM
    response = chain.invoke(
        {"question": state["standalone_query"], "context": context}
    )
    generation = extract_text(response.content)
    return {
        "generation": generation,
        "messages": [AIMessage(content=generation)],
    }


# --- Funzioni di supporto ---


def format_docs(docs: list[Document]) -> str:
    """Formatta i documenti recuperati includendo fonte e sezione."""
    formatted: list[str] = []
    for doc in docs:
        source_doc = doc.metadata.get("source_doc", "sconosciuto")
        sezione_titolo = doc.metadata.get("sezione_titolo", "non specificata")
        formatted.append(
            f"[Documento: {source_doc} | Sezione: {sezione_titolo}]\n{doc.page_content}"
        )
    return "\n\n".join(formatted)


def extract_text(content: Any) -> str:
    """Estrae il testo pulito dal contenuto di una risposta LLM."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()
