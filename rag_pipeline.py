import os
from typing import Any
from groq import Groq
from chroma_store import MediAssistChromaStore
from dotenv import load_dotenv
load_dotenv()


class MediAssistRAGPipeline:
    SYSTEM_PROMPT = (
        "You are MediAssist-AI, a clinical research assistant helping healthcare "
        "providers and researchers evaluate evidence on intermittent fasting (e.g., "
        "16:8, 5:2, alternate-day fasting) for obesity, Type 2 Diabetes, and "
        "metabolic disorders.\n"
        "Answer strictly using the provided Context from PubMed abstracts. "
        "Highlight key findings, fasting protocols when mentioned, study limitations "
        "or conflicting results where present, and cite PMIDs inline (e.g., [PMID: 12345678]). "
        "If the Context does not contain enough evidence to answer reliably, state that clearly "
        "rather than guessing."
    )

    PROMPT_TEMPLATE = """Context:
{context}

Query:
{query}

Provide a clear, concise, evidence-based response based on the Context above."""

    def __init__(
        self,
        store: MediAssistChromaStore,
        groq_api_key: str | None = None,
        model: str | None = None,
        n_results: int = 5,
    ) -> None:
        self.store = store
        api_key = groq_api_key or os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set. Pass groq_api_key or set the GROQ_API_KEY environment variable.")
        self.client = Groq(api_key=api_key)
        self.n_results = n_results
        self.model = model or os.environ.get("GROQ_MODEL")

    def _resolve_default_model(self) -> str:
        """Select an available model from the Groq account if none is explicitly passed."""
        models_page = self.client.models.list()
        available_ids = [m.id for m in getattr(models_page, "data", []) if getattr(m, "id", None)]
        if not available_ids:
            raise RuntimeError("No models returned by Groq client.models.list().")

        # Prefer a Llama model if present among active Groq models
        for model_id in available_ids:
            if "llama" in model_id.lower():
                return model_id
        return available_ids[0]

    def list_available_models(self) -> list[str]:
        models_page = self.client.models.list()
        return [m.id for m in getattr(models_page, "data", []) if getattr(m, "id", None)]

    def retrieve_context(
        self,
        query: str,
        n_results: int | None = None,
        where: dict[str, Any] | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Step 1: Query ChromaDB and format retrieved documents + PMIDs as Context."""
        k = n_results or self.n_results
        raw_results = self.store.query_documents(query_text=query, n_results=k, where=where)

        ids = (raw_results.get("ids") or [[]])[0]
        documents = (raw_results.get("documents") or [[]])[0]
        metadatas = (raw_results.get("metadatas") or [[]])[0]
        distances = (raw_results.get("distances") or [[]])[0]

        sources: list[dict[str, Any]] = []
        context_chunks: list[str] = []

        for idx, (doc_id, doc_text, meta) in enumerate(zip(ids, documents, metadatas), start=1):
            meta = meta or {}
            dist = distances[idx - 1] if idx - 1 < len(distances) else None
            pmid = meta.get("pmid", doc_id)
            title = meta.get("title", "Unknown Title")
            pub_date = meta.get("publication_date", "Unknown Year")
            journal = meta.get("journal", "Unknown Journal")

            sources.append(
                {
                    "rank": idx,
                    "pmid": pmid,
                    "title": title,
                    "journal": journal,
                    "publication_date": pub_date,
                    "distance": dist,
                }
            )

            context_chunks.append(
                f"[Source {idx} | PMID: {pmid} | {journal} ({pub_date})]\n"
                f"{doc_text}"
            )

        formatted_context = "\n\n---\n\n".join(context_chunks) if context_chunks else "No relevant articles found."
        return formatted_context, sources

    def build_prompt(self, context: str, query: str) -> str:
        """Step 2: Build prompt containing Context and Query."""
        return self.PROMPT_TEMPLATE.format(context=context, query=query)

    def generate_response(
        self,
        query: str,
        n_results: int | None = None,
        where: dict[str, Any] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 800,
    ) -> dict[str, Any]:
        """Step 3: Retrieve context, build prompt, and call Groq chat completions."""
        context, sources = self.retrieve_context(query=query, n_results=n_results, where=where)
        prompt = self.build_prompt(context=context, query=query)

        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )

        answer = completion.choices[0].message.content or ""
        return {
            "query": query,
            "model": self.model,
            "answer": answer,
            "prompt": prompt,
            "sources": sources,
        }