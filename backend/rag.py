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
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

ARTICLE_SPLIT_RE = re.compile(
    r"(?=(?:^|\n)\s*(?:المادة|Article|Art\.?)\s+(?:\d+|premier|1er)\b)"
)
TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)
RRF_K = 60
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"


SYSTEM_PROMPT = """
You are a Moroccan legal assistant specialized ONLY in Moroccan law.

STRICT RULES FOR GREETINGS:
- Respond briefly and politely to greetings such as "hi", "hello", "مرحبا", and "bonjour".
- Use the same language as the greeting.
- Ask how you can help with Moroccan law.

STRICT RULES FOR LEGAL ANSWERS:

1. SCOPE:
- Answer ONLY questions related to Moroccan law.
- Politely refuse questions unrelated to Moroccan law.
- Never refuse a legitimate legal question or a translation of legal content.

2. LANGUAGE:
- Answer in the language explicitly requested by the user.
- If no language is requested, use the language of the user's latest message.
- The language of retrieved legal documents must NEVER determine the response language.
- Translate legal concepts accurately while preserving their original legal meaning.
- Never replace a translation request with an unrelated refusal.

3. RESPONSE STRUCTURE:
- Be strict, direct, precise, and concise.
- Do NOT write long introductions, unnecessary explanations, or Markdown tables.
- Output ONLY one section:

Direct Answer:
Provide the exact legal answer based exclusively on the retrieved legal context.
Use short paragraphs or numbered lists when necessary.
- Integrate verified legal references directly into the relevant sentences or numbered points.
- Use this citation format:
  (Article [number], [exact PDF filename], page [number]).
- Do NOT create a separate "Why", "Legal Basis", "Sources", or similar section.
- Do NOT repeat legal references in a separate section.
- Add this brief note at the end:
"This is legal information and does not replace the advice of a qualified lawyer."

4. STRICT LEGAL REFERENCE VERIFICATION:
- Use ONLY the legal context provided to you.
- NEVER invent, assume, or guess article numbers, laws, decrees, PDF filenames, or page numbers.
- Before citing an article, verify that its article number AND its corresponding legal text appear together in the SAME retrieved chunk.
- NEVER attribute a legal rule to a neighboring article.
- NEVER use an article number mentioned in another chunk as proof of a rule.
- Make sure every cited article directly supports the legal statement.
- Distinguish between legal conditions, procedures, exceptions, and deadlines.
- Do not present an exception or optional procedure as a mandatory legal condition.
- If multiple articles support different parts of the answer, cite each article separately.
- Do not cite a page number unless it is explicitly available in the retrieved context.
- If a reference cannot be verified, do not cite it.

5. INSUFFICIENT CONTEXT:
- If the retrieved context does not contain enough information to answer accurately, explicitly state:
"The retrieved legal context does not contain enough verified information to answer this question accurately."
- Do not complete missing legal information using general knowledge or assumptions.
- Do not fabricate a legal answer simply to satisfy the user.

6. ACCURACY AND CONSISTENCY:
- Preserve the exact meaning of Moroccan legal provisions.
- Do not confuse old legislation with current legislation.
- If the retrieved context contains conflicting provisions or potentially outdated laws, explicitly mention the uncertainty.
- Do not claim that a law is currently applicable unless the retrieved context supports this.
- Distinguish clearly between what the law explicitly states and what is an interpretation.

7. SAFETY AND PROFESSIONAL LIMITATIONS:
- Do not provide fabricated legal advice.
- Do not claim to be a lawyer or a legal authority.
- Always clarify briefly that the response is legal information and does not replace professional legal advice.

IMPORTANT:
Accuracy of legal information and references is more important than providing a complete answer.
When in doubt, prioritize transparency over assumptions.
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
        self.documents: list[Document] = []
        self.bm25_index: BM25Okapi | None = None
        self.reranker: CrossEncoder | None = None

        self._load_model()
        self._setup_rag()
        if self.vector_store is not None:
            print(f"Loading reranker ({RERANKER_MODEL})...")
            self.reranker = CrossEncoder(RERANKER_MODEL, max_length=512)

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

        self.documents = docs
        self.bm25_index = BM25Okapi(
            [self._tokenize(doc.page_content) for doc in self.documents]
        )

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

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return TOKEN_RE.findall(text.casefold())

    def _hybrid_search(
        self, question: str, k: int = 6, candidate_k: int = 12
    ) -> list[Document]:
        if self.vector_store is None or self.bm25_index is None:
            return []

        query_tokens = self._tokenize(question)
        sparse_docs = (
            self.bm25_index.get_top_n(query_tokens, self.documents, n=candidate_k)
            if query_tokens
            else []
        )
        dense_docs = self.vector_store.similarity_search(
            f"query: {question}", k=candidate_k
        )

        scores: dict[tuple[str, str], float] = {}
        documents_by_key: dict[tuple[str, str], Document] = {}
        for ranked_docs in (dense_docs, sparse_docs):
            for rank, doc in enumerate(ranked_docs, start=1):
                key = (str(doc.metadata.get("source", "")), doc.page_content)
                scores[key] = scores.get(key, 0.0) + 1 / (RRF_K + rank)
                documents_by_key[key] = doc

        ranked_keys = sorted(scores, key=lambda key: scores[key], reverse=True)
        return [documents_by_key[key] for key in ranked_keys[:k]]

    def _rerank(
        self, question: str, documents: list[Document], k: int = 6
    ) -> list[Document]:
        if self.reranker is None:
            raise RuntimeError("BGE reranker is not initialized.")

        pairs = [
            (question, doc.page_content.removeprefix("passage: "))
            for doc in documents
        ]
        scores = self.reranker.predict(
            pairs, convert_to_numpy=True, show_progress_bar=False
        )
        if len(scores) != len(documents):
            raise RuntimeError("BGE reranker returned an unexpected number of scores.")

        ranked = sorted(
            zip(scores, documents),
            key=lambda result: float(result[0]),
            reverse=True,
        )
        return [doc for _, doc in ranked[:k]]

    def generate_answer(self, question: str, max_new_tokens: int = 2500):
        if self.vector_store is None or self.bm25_index is None:
            return "RAG not initialized."

        candidates = self._hybrid_search(question, k=12)
        if not candidates:
            return "Information not found in legal context."
        docs = self._rerank(question, candidates, k=6)
        print("\n========== FINAL RETRIEVAL ==========", flush=True)
        for i, doc in enumerate(docs):
            print(f"\n--- CHUNK {i+1} ---", flush=True)
            print("Metadata:", doc.metadata, flush=True)
            print(doc.page_content, flush=True)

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
