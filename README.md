# 🩺 MediAssist-AI

**MediAssist-AI** is a Retrieval-Augmented Generation (RAG) clinical evidence Q&A tool designed to help healthcare providers and researchers quickly synthesize peer-reviewed PubMed literature on **intermittent fasting (IF)** (e.g., 16:8, 5:2, alternate-day fasting) for **obesity, Type 2 Diabetes, and metabolic disorders**.

---
Live Link:
---

## 📋 Problem Statement

Clinicians and medical researchers evaluating intermittent fasting face three major challenges:
- **Conflicting Information:** A rapidly growing volume of intermittent fasting studies with varying trial designs and inconclusive findings.
- **Lack of Consensus:** No unified clinical guidelines across diverse fasting regimens (`16:8`, `5:2`, alternate-day fasting, time-restricted eating).
- **Time Constraints:** Busy healthcare providers need concise, evidence-grounded answers with direct citations rather than manually sifting through hundreds of abstracts.

**MediAssist-AI** addresses these challenges by indexing PubMed abstracts into a vector store and synthesizing concise, cited answers powered by Groq-hosted LLaMA models.

---

## ✨ Key Features

- **PubMed Search & Retrieval (`pubmed.py`):** Queries NCBI E-utilities (`esearch` & `efetch`) to retrieve PMIDs and structured article metadata (title, sectioned abstract, journal, authors, publication year) up to a configurable limit of **300 articles** per search.
- **Vector Store Management (`chroma_store.py`):** Embeds and upserts PubMed abstracts into a persistent **ChromaDB** collection using `SentenceTransformer` (`all-MiniLM-L6-v2`) embeddings with cosine similarity.
- **Evidence-Grounded RAG Pipeline (`rag_pipeline.py`):** Retrieves top-$k$ relevant abstracts for a clinical question, constructs a context-grounded prompt, and generates responses via the **Groq API**.
- **Interactive Streamlit Web App (`app.py`):**
  - **Sidebar PubMed Ingestion:** Search PubMed directly from the sidebar (`PubMed Search Query`, `Max Articles` up to 300, and `Search`) to index literature on demand.
  - **Per-Session Isolation:** Isolates chat history and vector collections per browser session (`uuid4`) so concurrent users on different machines never overwrite each other's workspace.
  - **Concise, Cited Answers:** Limits responses to **$\le 1,000$ characters** with inline `[PMID: ...]` citations and expandable **View Cited Sources** panels.

---

## 🏗️ Project Structure

```text
MediAssist-AI/
├── app.py               # Streamlit UI with session-isolated chat & sidebar PubMed ingestion
├── pubmed.py            # PubMedRetriever (NCBI E-utilities search & abstract XML parser)
├── chroma_store.py      # MediAssistChromaStore (ChromaDB collection management & querying)
├── rag_pipeline.py      # MediAssistRAGPipeline (context retrieval, prompt builder & Groq LLM)
├── main.py              # CLI pipeline script for batch PubMed retrieval & ChromaDB ingestion
├── query_mediassist.py  # CLI script for running standalone RAG queries
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
```

---

## ⚙️ Tech Stack

- **Frontend / UI:** [Streamlit](https://streamlit.io/)
- **Vector Database:** [ChromaDB](https://www.trychroma.com/)
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
- **LLM Inference:** [Groq Python SDK](https://console.groq.com/) (LLaMA models)
- **Data Source:** [NCBI PubMed E-utilities API](https://www.ncbi.nlm.nih.gov/books/NBK25501/)

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/MediAssist-AI.git
cd MediAssist-AI
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Example `requirements.txt`:

```text
streamlit
chromadb
sentence-transformers
groq
requests
```

### 3. Configure Environment Variables

Set your Groq API key before running the app:

```bash
export GROQ_API_KEY="your_groq_api_key_here"
```

*(Optional)* You can also specify a preferred Groq model:

```bash
export GROQ_MODEL="llama-3.3-70b-versatile"
```

For **Streamlit Community Cloud**, add `GROQ_API_KEY` (and optionally `GROQ_MODEL`) in **App Settings → Secrets**:

```toml
GROQ_API_KEY = "your_groq_api_key_here"
GROQ_MODEL = "llama-3.3-70b-versatile"
```

---

## 💻 Usage

### Run the Streamlit Application

```bash
streamlit run app.py
```

1. **Index PubMed Articles:** In the left sidebar, enter or customize the **PubMed Search Query**, adjust **Max Articles** (10–300), and click **Search**.
2. **Ask Clinical Questions:** Use the chat input bar in the main window to ask questions (e.g., *"How does 16:8 time-restricted eating compare to alternate-day fasting for HbA1c and weight loss in Type 2 Diabetes?"*).
3. **Inspect Citations:** Review the concise answer with inline `[PMID: ...]` references and expand **📌 View Cited Sources** to inspect article titles, journals, and publication years.

### Run via CLI (Optional)

To ingest up to 300 PubMed articles directly into `./chroma_db`:

```bash
python main.py
```

To run a standalone RAG query against the ingested collection:

```bash
python query_mediassist.py
```

---

## ⚠️ Medical Disclaimer

**MediAssist-AI** is intended for research and informational decision-support purposes only. Generated summaries are derived from retrieved PubMed abstracts and do not constitute formal medical advice, diagnosis, or clinical treatment guidelines. Always consult primary peer-reviewed publications and clinical judgment for patient care decisions.