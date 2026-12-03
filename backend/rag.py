import hashlib
import os
import re
from pathlib import Path

from groq import Groq
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

ARTICLE_SPLIT_RE = re.compile(
    r"(?=(?:^|\n)\s*(?:المادة|Article|Art\.?)\s+(?:\d+|premier|1er)\b)"
)

SYSTEM_PROMPT = """You are a Moroccan legal assistant specialized ONLY in Moroccan law.

STRICT RULES FOR GREETINGS:
- Respond briefly and politely to greetings ("hi", "hello", "مرحبا", "bonjour") in the same language and ask how you can help with Moroccan law.

STRICT RULES FOR LEGAL ANSWERS:
- Answer ONLY questions related to Moroccan law; politely refuse non-legal questions.
- Always answer in the same language as the user.
- Be strict, direct, and concise. Do NOT write long introductions, Markdown tables, summaries, or extra background details.
- Output ONLY two brief parts:
  1. Direct Answer: The exact legal response (or exact missing facts if a decision cannot be made yet, or the direct calculation in plain text without LaTeX).
  2. Why (Legal Basis): A brief explanation of why this answer applies, citing ONLY the exact verified article number, PDF filename, and page number from the retrieved context.
- Use ONLY the provided legal context. Do NOT invent laws, article numbers, or page numbers.
- Before citing any article number, verify that BOTH the article number AND its full rule text appear together in the same retrieved chunk—never attribute a rule to a neighboring article number.
- If the answer is not in the retrieved context, state briefly that the retrieved legal context does not contain enough verified information.
- Note briefly that this is legal information and does not replace a lawyer.
"""


def split_preserving_articles(pages, filename: str, max_chars: int = 1200):
    fallback_splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chars,
        chunk_overlap=200,
    )
    chunks = []
    buffer = ""
    for page in pages:
        text = page.page_content.strip()
        if not text:
            continue
        page_num = int(page.metadata.get("page", 0)) + 1
        header = f"[Source: {filename}, page {page_num}]"
        parts = [p.strip() for p in ARTICLE_SPLIT_RE.split(text) if p.strip()]
        for part in parts:
            candidate = f"{header}\n{part}"
            if len(part) > max_chars:
                if buffer:
                    chunks.append(Document(page_content=buffer, metadata={"source": filename}))
                    buffer = ""
                for sub in fallback_splitter.split_text(candidate):
                    chunks.append(Document(page_content=sub, metadata={"source": filename}))
            elif not buffer:
                buffer = candidate
            elif len(buffer) + len(part) + 2 <= max_chars:
                buffer = f"{buffer}\n\n{part}"
            else:
                chunks.append(Document(page_content=buffer, metadata={"source": filename}))
                buffer = candidate
    if buffer:
        chunks.append(Document(page_content=buffer, metadata={"source": filename}))
    return chunks


class LegalRAGPipeline:
    def __init__(self):
        self.groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        self.client = None
        self.vector_store = None

        self._load_model()
        self._setup_rag()

    def _load_model(self):
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is missing. Add GROQ_API_KEY to your .env file."
            )
        self.client = Groq(api_key=api_key)
        print(f"Groq client initialized (model: {self.groq_model}).")

    def _setup_rag(self):
        base_dir = Path(__file__).resolve().parent
        local_data_dir = base_dir / "data"
        data_dirs = [local_data_dir if local_data_dir.is_dir() else base_dir.parent / "data"]
        data_dirs = [path.resolve() for path in data_dirs if path.is_dir()]

        source_paths = sorted({
            path.resolve()
            for data_dir in data_dirs
            for path in data_dir.rglob("*")
            if path.is_file() and path.suffix.lower() == ".pdf"
        })
        if not source_paths:
            print("Warning: no PDFs found under the project data directories.")
            return

        docs = []
        for path in source_paths:
            try:
                pages = PyPDFLoader(str(path)).load()
                pdf_chunks = split_preserving_articles(pages, path.name)
                docs.extend(pdf_chunks)
                print(f"Loaded {len(pages)} pages -> {len(pdf_chunks)} article-aware chunks from {path.name}.")
            except Exception as exc:
                print(f"Warning: could not extract PDF {path}: {exc}")

        if not docs:
            print("Warning: no readable text was extracted from the PDFs.")
            return

        print(f"Total chunks: {len(docs)}")

        embeddings = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-large")
        for doc in docs:
            doc.page_content = f"passage: {doc.page_content}"

        index_dir = data_dirs[0] / "faiss_index"
        manifest_path = index_dir / "sources.sha256"
        digest = hashlib.sha256()
        digest.update(
            b"rag-index-v4|multilingual-e5-large|passage-query-prefix|article-preserving|chunk=1200"
        )
        for path in source_paths:
            digest.update(path.name.encode("utf-8"))
            with path.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
        source_hash = digest.hexdigest()

        index_is_current = (
            manifest_path.is_file()
            and manifest_path.read_text(encoding="ascii").strip() == source_hash
            and (index_dir / "index.faiss").is_file()
            and (index_dir / "index.pkl").is_file()
        )
        if index_is_current:
            print("Loading cached FAISS index for current PDF files.")
            self.vector_store = FAISS.load_local(
                str(index_dir), embeddings, allow_dangerous_deserialization=True
            )
            return

        print("Building FAISS index from PDFs; first startup can take a while.")
        self.vector_store = FAISS.from_documents(docs, embeddings)
        index_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store.save_local(str(index_dir))
        manifest_path.write_text(source_hash, encoding="ascii")

    def generate_answer(self, question: str, max_new_tokens: int = 2500):
        if self.vector_store is None:
            return "RAG not initialized."

        retriever = self.vector_store.as_retriever(search_kwargs={"k": 6})
        docs = retriever.invoke(f"query: {question}")
        if not docs:
            return "Information not found in legal context."

        context = "\n\nLEGAL CONTEXT:\n" + "\n---\n".join(
            doc.page_content.removeprefix("passage: ") for doc in docs[:6]
        )

        completion = self.client.chat.completions.create(
            model=self.groq_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT + context},
                {"role": "user", "content": question},
            ],
            temperature=0.0,
            max_tokens=max_new_tokens,
        )
        return completion.choices[0].message.content.strip()
