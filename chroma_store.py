from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils import embedding_functions


class MediAssistChromaStore:
    def __init__(
        self,
        persist_dir: str = "./chroma_db",
        collection_name: str = "intermittent_fasting_pubmed",
        embedding_model: str = "all-MiniLM-L6-v2",
    ) -> None:
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embedding_model
        )
        self.collection_name = collection_name
        self.collection = self.get_or_create_collection(collection_name)

    def get_or_create_collection(self, collection_name: str | None = None):
        name = collection_name or self.collection_name
        self.collection_name = name
        self.collection = self.client.get_or_create_collection(
            name=name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        return self.collection

    def list_collections(self) -> list[str]:
        return [col.name for col in self.client.list_collections()]

    def delete_collection(self, collection_name: str | None = None) -> None:
        name = collection_name or self.collection_name
        self.client.delete_collection(name=name)
        if name == self.collection_name:
            self.collection = None

    @staticmethod
    def _format_article_text(article: dict[str, Any]) -> str:
        title = article.get("title", "No Title")
        journal = article.get("journal", "Unknown Journal")
        pub_date = article.get("publication_date", "Unknown Year")
        abstract_obj = article.get("abstract", {})

        if isinstance(abstract_obj, dict):
            abstract_text = "\n".join(
                f"{label}: {text}" for label, text in abstract_obj.items() if text
            )
        else:
            abstract_text = str(abstract_obj)

        return (
            f"Title: {title}\n"
            f"Journal: {journal} ({pub_date})\n"
            f"Abstract:\n{abstract_text}"
        )

    @staticmethod
    def _format_metadata(article: dict[str, Any], search_term: str) -> dict[str, str]:
        return {
            "pmid": str(article.get("pmid", "")),
            "title": str(article.get("title", "No Title"))[:500],
            "journal": str(article.get("journal", "Unknown Journal"))[:250],
            "authors": str(article.get("authors", "No Authors"))[:500],
            "publication_date": str(article.get("publication_date", "Unknown Year")),
            "search_term": search_term[:200],
        }

    def ingest_articles(
        self,
        articles: list[dict[str, Any]],
        search_term: str = "",
        batch_size: int = 100,
    ) -> int:
        if self.collection is None:
            self.get_or_create_collection()

        valid_articles = [a for a in articles if a.get("pmid")]
        total_ingested = 0

        for i in range(0, len(valid_articles), batch_size):
            batch = valid_articles[i : i + batch_size]
            ids = [str(item["pmid"]) for item in batch]
            documents = [self._format_article_text(item) for item in batch]
            metadatas = [self._format_metadata(item, search_term) for item in batch]

            # upsert makes re-runs idempotent if PMIDs overlap across queries
            self.collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
            )
            total_ingested += len(batch)

        return total_ingested

    def query_documents(
        self,
        query_text: str,
        n_results: int = 5,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.collection is None:
            self.get_or_create_collection()

        return self.collection.query(
            query_texts=[query_text],
            n_results=n_results,
            where=where,
        )

    def get_by_pmids(self, pmids: list[str]) -> dict[str, Any]:
        if self.collection is None:
            self.get_or_create_collection()

        return self.collection.get(ids=[str(pmid) for pmid in pmids])

    def count(self) -> int:
        if self.collection is None:
            return 0
        return self.collection.count()