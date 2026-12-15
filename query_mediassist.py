from chroma_store import MediAssistChromaStore
from rag_pipeline import MediAssistRAGPipeline


def main() -> None:
    store = MediAssistChromaStore(
        persist_dir="./chroma_db",
        collection_name="intermittent_fasting_pubmed",
    )

    # Optionally pass model="<active_groq_model_id>" or omit to auto-pick from client.models.list()
    rag = MediAssistRAGPipeline(store=store, n_results=5)
    print("Using Groq model:", rag.model)

    user_question = (
        "What does the literature say about time-restricted eating (like 16:8) "
        "versus alternate-day fasting for HbA1c and weight loss in Type 2 Diabetes?"
    )

    result = rag.generate_response(query=user_question, n_results=5)

    print("\n=== Answer ===\n")
    print(result["answer"])

    print("\n=== Retrieved Sources ===")
    for src in result["sources"]:
        dist_str = f"{src['distance']:.4f}" if src["distance"] is not None else "N/A"
        print(
            f"[{src['rank']}] PMID {src['pmid']} | {src['title']} "
            f"({src['publication_date']}) | dist={dist_str}"
        )


if __name__ == "__main__":
    main()