# Nodi operativi e funzioni di supporto per il grafo RAG UniSi.

from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, SystemMessage, trim_messages
from langchain_core.prompts import ChatPromptTemplate
from sentence_transformers import CrossEncoder
from langchain_core.output_parsers import StrOutputParser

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

# lista dei documenti
ALL_DOCS: list[str] = ["manifesto_lm", "manifesto_lt", "guida_laurea"]

# messaggio di fallback in caso di non pertinenza ai documenti
NOT_FOUND_MESSAGE: str = (
    "Non ho trovato questa informazione nei documenti ufficiali dell'Università di Siena "
    "indicizzati (Manifesto Lauree Magistrali, Manifesto Lauree Triennali e Ciclo Unico, "
    "Guida alla domanda di laurea online)."
)

# prompt per il router
# riscrive la query dell'utente e seleziona i documenti pertinenti
ROUTER_SYSTEM_PROMPT: str = (
    "Sei un assistente per il routing delle domande sui regolamenti dell'Università di Siena (a.a. 2026/2027). "
    "Hai accesso a tre documenti ufficiali:\n"
    "- manifesto_lm: Manifesto degli Studi per le lauree magistrali biennali (iscrizioni, requisiti curriculari, tasse, trasferimenti, carriere).\n"
    "- manifesto_lt: Manifesto degli Studi per le lauree triennali e magistrali a ciclo unico (immatricolazioni, test di ingresso, tasse, trasferimenti, carriere).\n"
    "- guida_laurea: Guida operativa alla presentazione della domanda di laurea online e agli adempimenti per laureandi.\n\n"
    "Analizza la conversazione e:\n"
    "1. Riscrivi l'ultima domanda dell'utente (inclusi eventuali follow-up o riferimenti impliciti) in una user_query autonoma, chiara e completa in italiano. "
    "Preserva TUTTE le entità, i vincoli specifici, i nomi di corsi/dipartimenti, le date e i numeri menzionati dall'utente; non aggiungere vincoli o concetti non richiesti.\n"
    "2. Seleziona in target_docs esclusivamente i documenti pertinenti alla richiesta; se la domanda è generica o trasversale, seleziona tutti i documenti applicabili."
)

# prompt per valutare se i chunk recuperati sono pertinenti alla domanda fatta dall'utente
GRADE_PROMPT: ChatPromptTemplate = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Sei un valutatore di pertinenza per un sistema RAG sui documenti ufficiali dell'Università di Siena. "
            "Restituisci 'yes' quando i chunk recuperati contengono informazioni concrete e pertinenti "
            "per rispondere alla domanda oppure a una parte sostanziale di essa. "
            "Restituisci 'no' solo quando i chunk sono fuori tema o non forniscono elementi concreti utili a rispondere.",
        ),
        (
            "human",
            "Domanda:\n{question}\n\nChunk recuperati:\n{context}",
        ),
    ]
)

# prompt per riscrivere la query dell'utente
# utilizzato nel caso in cui la query non venga trovata nei documenti
# utile soprattutto se la query contiene ambiguità, errori o è formulata in modo informale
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
        (
            "human", 
            "Domanda da riformulare:\n{question}"
        ),
    ]
)

# prompt per generare la risposta finale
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

# database vettoriale Chroma
VECTORSTORE: Chroma = Chroma(
    collection_name=CHROMA_COLLECTION,
    persist_directory=str(CHROMA_DIR),
    embedding_function=get_embeddings(),
)

# modelli
CROSS_ENCODER: CrossEncoder = CrossEncoder(RERANKER_MODEL, device=get_device())
FAST_LLM = get_fast_llm()
STRONG_LLM = get_strong_llm().with_fallbacks([FAST_LLM])


# Graph nodes

# Instrada la domanda sui documenti pertinenti e la parafrasa in user_query
def route_query(state: AgentState) -> dict[str, Any]:
    # trimmed_messages recupera gli ultimi 6 messaggi della conversazione
    # (compresa la query formulata dall'utente)
    trimmed_messages = trim_messages(
        state["messages"],
        max_tokens=6,
        strategy="last",
        token_counter=len,
        start_on="human",
        allow_partial=False,
    )

    # chiamo il router per ottenere la query riscritta e i documenti pertinenti
    router = FAST_LLM.with_structured_output(RouteQuery)
    result: RouteQuery = router.invoke(
        [SystemMessage(content=ROUTER_SYSTEM_PROMPT), *trimmed_messages]
    )
    if result.target_docs:
        target_docs = list(result.target_docs)
    else:
        target_docs = list(ALL_DOCS)

    # user_query e search_query coincidono in questo primo passo
    return {
        "user_query": result.user_query,
        "search_query": result.user_query,
        "target_docs": target_docs,
        "retry_count": 0,
    }


# Recupera i chunk da ChromaDB e li riordina con il cross-encoder
def retrieve_and_rerank(state: AgentState) -> dict[str, Any]:
    target_docs = state["target_docs"]
    query = state["search_query"]
    top_chunks: list[Document] = []

    # single-document case
    if len(target_docs) == 1:
        # recupera i chunk da ChromaDB con il filtro sul documento target
        chunks = VECTORSTORE.similarity_search(
            query,
            k=TOP_K_RETRIEVE,
            filter={"source_doc": target_docs[0]},
        )

        # riordina i chunk appena trovati da ChromaDB con il cross-encoder
        ranked = CROSS_ENCODER.rank(
            query,
            [chunk.page_content for chunk in chunks],
        )
        
        # prendo i primi TOP_N_RERANK chunk
        for item in ranked[:TOP_N_RERANK]:
            top_chunks.append(chunks[item["corpus_id"]])
        return {"retrieved_chunks": top_chunks}

    # multi-document case (len(target_docs) > 1)
    k_per_doc = max(5, TOP_K_RETRIEVE // len(target_docs))
    n_per_doc = max(2, TOP_N_RERANK // len(target_docs))
    scored_chunks: list[tuple[float, Document]] = []

    for doc_name in target_docs:
        # recupera i chunk da ChromaDB con il filtro sul documento target
        chunks = VECTORSTORE.similarity_search(
            query,
            k=k_per_doc,
            filter={"source_doc": doc_name},
        )

        # riordina i chunk appena trovati da ChromaDB con il cross-encoder
        ranked = CROSS_ENCODER.rank(
            query,
            [chunk.page_content for chunk in chunks],
        )

        # prendo i primi n_per_doc chunk per ogni documento target
        for item in ranked[:n_per_doc]:
            scored_chunks.append((float(item["score"]), chunks[item["corpus_id"]]))

    scored_chunks.sort(key=get_score, reverse=True)
    for _, chunk in scored_chunks:
        top_chunks.append(chunk)
    return {"retrieved_chunks": top_chunks}


# Valuta la pertinenza dei chunk recuperati rispetto alla domanda
def grade_chunks(state: AgentState) -> dict[str, Any]:

    # recupero fonte, sezione e contenuto dei chunk recuperati
    context = format_chunks(state["retrieved_chunks"])
    grader = GRADE_PROMPT | FAST_LLM.with_structured_output(GradeResult)
    result: GradeResult = grader.invoke(
        {"question": state["user_query"], "context": context}
    )
    return {"relevant": result.relevant == "yes"}


# Riformula la domanda con terminologia amministrativa UniSi per un nuovo tentativo
# Nel nuovo tentativo la user_query rimane quella originale fatta dall'utente
# la search_query viene riscritta con terminologia amministrativa UniSi
def rewrite_query(state: AgentState) -> dict[str, Any]:
    chain = REWRITE_PROMPT | FAST_LLM | StrOutputParser()
    rewritten = chain.invoke({"question": state["user_query"]}).strip() or state["user_query"]
    return {
        "search_query": rewritten,
        "retry_count": state["retry_count"] + 1,
    }


# Genera la risposta finale basata sul contesto o un messaggio di not found
def generate_answer(state: AgentState) -> dict[str, Any]:
    if not state["relevant"]:
        return {
            "generation": NOT_FOUND_MESSAGE,
            "messages": [AIMessage(content=NOT_FOUND_MESSAGE)],
        }

    context = format_chunks(state["retrieved_chunks"])
    chain = ANSWER_PROMPT | STRONG_LLM | StrOutputParser()
    generation = chain.invoke(
        {"question": state["user_query"], "context": context}
    ).strip()
    return {
        "generation": generation,
        "messages": [AIMessage(content=generation)],
    }


# Helper functions

# Formatta i chunk recuperati includendo fonte e sezione
def format_chunks(chunks: list[Document]) -> str:
    formatted: list[str] = []
    for chunk in chunks:
        source_doc = chunk.metadata.get("source_doc", "sconosciuto")
        sezione_titolo = chunk.metadata.get("sezione_titolo", "non specificata")
        formatted.append(
            f"[Documento: {source_doc} | Sezione: {sezione_titolo}]\n{chunk.page_content}"
        )
    return "\n\n".join(formatted)


# Restituisce il punteggio dalla coppia (score, chunk) per l'ordinamento
def get_score(pair: tuple[float, Document]) -> float:
    return pair[0]
