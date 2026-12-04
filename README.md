# 🏛️ AtlasLegalAI - Moroccan Legal Assistant

AtlasLegalAI is an advanced, robust Retrieval-Augmented Generation (RAG) system specialized in Moroccan law. By integrating a fine-tuned Qwen 2.5 foundation model (via Unsloth) and FAISS-based vector retrieval, AtlasLegalAI aims to provide highly accurate, legally-focused answers relying exclusively on validated Moroccan legal texts.

---

## 🌟 Key Features
- **Moroccan Legal Expertise:** Responses are strictly constrained to Moroccan legal knowledge context.
- **LLM Inference:** Generates answers through the Groq API using the model configured by `GROQ_MODEL`.
- **Multilingual RAG Pipeline:** Retrieves legal passages with multilingual E5 dense search and BM25 sparse search, fuses the results with Reciprocal Rank Fusion, then reranks them using `BAAI/bge-reranker-v2-m3`.
- **Modern Web Interface:** A sleek and responsive React application powered by Vite and Tailwind CSS.
- **Scalable Backend:** Standardized API endpoints built with FastAPI.

---

## 📐 Architecture & Pipeline

### System Architecture
The application follows a client-server architecture, enabling seamless integration between the modern React frontend and the powerful AI backend.

```mermaid
graph LR
    User([User]) -->|HTTP Request| Frontend[React Frontend UI]
    Frontend -->|JSON/REST API| FastAPI[FastAPI Backend]
    FastAPI -->     RAG[RAG Engine]
    RAG --> LORA[Groq LLM]
    RAG --> RET[FAISS + BM25 + BGE Reranker]
```

### RAG Data Pipeline
AtlasLegalAI strictly controls context retrieved to ensure the LLM generates accurate and non-hallucinated Moroccan legal insights.

```mermaid
flowchart TD
    subgraph DataIngestion [Data Ingestion]
        A[Moroccan law PDFs] --> B[Article-aware chunks]
        B --> C[Multilingual E5 embeddings]
        C --> D[(FAISS vector index)]
        B --> S[BM25 sparse index]
    end

    subgraph InferenceWorkflow [Inference Workflow]
        Q([User Question]) --> V[Dense retrieval]
        Q --> W[BM25 retrieval]
        D --> V
        S --> W
        V --> F[RRF fusion]
        W --> F
        F --> RR[BGE reranker v2 M3]
        RR --> E[Prompt Formatter]
        E --> LLM[Groq LLM]
        LLM --> ANS([Final Answer])
    end
```

---

## 🛠️ Tech Stack
- **Backend:** Python 3.10+, FastAPI, Transformers, LangChain, FAISS, BM25, BGE reranker, PyTorch
- **Frontend:** Node.js, React 19, Vite, Tailwind CSS 4
- **Models:**
  - Chat model: configured with `GROQ_MODEL` (default: `openai/gpt-oss-120b`)
  - Embeddings: `intfloat/multilingual-e5-large`
  - Reranker: `BAAI/bge-reranker-v2-m3`

---

## 📋 Prerequisites
- **Python 3.10+**
- **Node.js 18+** (for the frontend)
- **NVIDIA GPU** with CUDA drivers (required for `unsloth` and 4-bit model inference)

---

## 🚀 Setup Instructions

### 1. Backend Setup
The backend contains the inference engine and the FastAPI server.

```bash
# 1. Navigate to the backend directory
cd backend

# 2. Create and activate a Python virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Prepare Models
# Note: Ensure that the fine-tuned LoRA weights are placed into `backend/models/lora/`.
```

### 2. Frontend Setup
The frontend hosts the ChatBot UI.

```bash
# 1. Navigate to the frontend directory
cd frontend

# 2. Install NPM packages
npm install
```

---

## ⚙️ How to Run

### Step 1: Start the Backend API
Run the FastAPI application from within the active virtual environment:
```bash
cd backend
source venv/bin/activate
python main.py
```
> The API will be available at `http://0.0.0.0:8000`. Wait for the console log indicating `Model Ready!` before sending requests.

### Step 2: Start the Frontend App
In a new terminal window, spin up the development server:
```bash
cd frontend
npm run dev
```
> Access the graphical interface via the local host link provided by Vite (e.g., `http://localhost:5173`).

---

## 📚 Managing Data

### Initial Knowledge Base
At runtime, the backend builds its legal knowledge base from the PDFs in `data/pdfs/`. It creates article-aware chunks, uses FAISS for dense search and BM25 for sparse search, then reranks the fused candidates with `BAAI/bge-reranker-v2-m3`. The JSONL training data is not used by the chat API.

Each chunk retains its PDF filename, one-based PDF page, article number, and the
page where the article heading was found. Articles spanning consecutive pages
retain that heading provenance, while page gaps, blank pages, and section headings
break continuation tracking. Chunks never combine different pages or articles.

After reranking, the context is expanded with at most 18 additional chunks from
the same PDF: continuations of selected articles, explicitly referenced article
numbers/ranges, and the first article following a retrieved section heading.
Expansion follows one level of references and preserves each chunk's page.
This restores provisions such as article 94 when retrieval selects only the
Chiqaq chapter heading or an article referring to articles 94–97.

The model returns structured paragraphs with supporting chunk IDs and exact
excerpts. The backend validates those IDs and excerpts, then inserts references
from chunk metadata. Unknown IDs, mismatched excerpts, missing page metadata,
manually written references, and malformed output return an insufficient-context
message. After those checks, a separate model call reviews whether the cited
passages support each claim, whether the general rule was omitted, whether legal
procedures were confused, and whether the answer follows the requested language.
An approved draft is returned after citation validation. If rejected, the reviewer
can supply a corrected answer grounded in the same context; its citations are
validated again before display. Without a valid correction, an insufficient-context
message is returned. Groq JSON validation failures and malformed JSON get one
retry in text mode with local JSON validation. Repeated format failures produce a
controlled generation/verification failure message. Review adds a second Groq call.
Model review reduces unsupported interpretations but does not prove legal
correctness or correct errors in PDF text extraction.

Restart the backend after updating. Its index version automatically invalidates
older cached chunks and rebuilds FAISS on the next startup.

Run citation regression tests without downloading models or calling Groq:

```bash
python -m unittest discover -s backend/tests -v
```

---
*Disclaimer: AtlasLegalAI provides AI-generated responses based on retrieved legal documents. It is designed to assist with navigating legal contexts but does not replace professional legal counsel.*
