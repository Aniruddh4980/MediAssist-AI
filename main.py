from chroma_store import MediAssistChromaStore
from pubmed import PubMedRetriever


def run_pipeline(
    search_term: str = (
        '("intermittent fasting" OR "time-restricted feeding" OR "alternate day fasting") '
        'AND ("obesity" OR "type 2 diabetes" OR "metabolic")'
    ),
    max_results: int = 300,
) -> None:
    # Enforce the 300-article ceiling
    capped_max = min(max_results, 300)

    # 1. Retrieve PMIDs (up to 300)
    pmids = PubMedRetriever.search_pubmed_articles(
        search_term=search_term,
        max_results=capped_max,
    )
    print(f"Retrieved {len(pmids)} PMIDs.")

    if not pmids:
        print("No PMIDs found for the given search term.")
        return

    # 2. Fetch article details across the retrieved PMIDs
    articles = PubMedRetriever.fetch_pubmed_abstracts(pmids)
    print(f"Fetched {len(articles)} articles.")

    # 3 & 4. Create/manage Chroma collection and ingest documents
    store = MediAssistChromaStore(
        persist_dir="./chroma_db",
        collection_name="intermittent_fasting_pubmed",
    )
    ingested_count = store.ingest_articles(articles=articles, search_term=search_term)
    print(f"Ingested {ingested_count} articles. Total in collection: {store.count()}")

    # 5. Test retrieval for RAG context
    sample_query = "effects of 16:8 intermittent fasting on glycemic control in type 2 diabetes"
    results = store.query_documents(query_text=sample_query, n_results=3)

    for rank, (doc_id, dist, meta) in enumerate(
        zip(
            results["ids"][0],
            results["distances"][0],
            results["metadatas"][0],
        ),
        start=1,
    ):
        print(f"\n[{rank}] PMID: {doc_id} | Distance: {dist:.4f}")
        print(f"Title: {meta.get('title')} ({meta.get('publication_date')})")


if __name__ == "__main__":
    run_pipeline(max_results=300)