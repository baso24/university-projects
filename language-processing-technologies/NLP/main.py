from langchain_core.messages import HumanMessage

from src.agent.graph import app
    
if __name__ == "__main__":
    print("Benvenuto nell'assistente UniSi (a.a. 2026/2027).")
    print("Digita la tua domanda oppure 'exit' per uscire.")

    config = {"configurable": {"thread_id": "sessione-1"}}

    while True:
        try:
            user_input = input("\nTu: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nArrivederci!")
            break

        if not user_input:
            continue

        if user_input.lower() in {"exit"}:
            print("Arrivederci!")
            break

        final_answer = ""
        events = app.stream(
            {"question": user_input, "messages": [HumanMessage(content=user_input)]},
            config=config,
            stream_mode="updates",
        )

        for update in events:
            for node_name, data in update.items():
                if node_name == "route_query":
                    docs = ", ".join(data["target_docs"])
                    print(
                        f"  [route_query] -> documenti: {docs} | query: {data['standalone_query']}"
                    )
                elif node_name == "retrieve_and_rerank":
                    print(
                        f"  [retrieve_and_rerank] -> trovati {len(data['retrieved_docs'])} chunk"
                    )
                elif node_name == "grade_documents":
                    relevant_label = "Sì" if data["relevant"] else "No"
                    print(f"  [grade_documents] -> pertinente: {relevant_label}")
                elif node_name == "rewrite_query":
                    print(
                        f"  [rewrite_query] -> nuova query: {data['search_query']} (tentativo {data['retry_count']})"
                    )
                elif node_name == "generate_answer":
                    final_answer = data["generation"]

        print(f"\nAssistente:\n{final_answer}")
