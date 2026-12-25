"""
Local RAG engine for Tips Hindawi University (THU).

Uses:
- pypdf for PDF extraction
- sentence-transformers for local embeddings (free, offline after first download)
- ChromaDB (persistent local storage) as the vector database
- Groq API (free-tier fast inference) for answer generation
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import chromadb
import requests
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PDF_PATH = Path(
    os.getenv("PDF_PATH", str(BASE_DIR / "Tips Hindawi University Info.pdf"))
)
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", str(BASE_DIR / "chroma_db")))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "thu_knowledge_base")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "700"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))

SYSTEM_PROMPT = (
    "You are a helpful, accurate assistant for Tips Hindawi University (THU). "
    "Answer the user's question using ONLY the provided context passages. "
    "When relevant, mention the source page number (for example, [Page 2]). "
    "If the answer is not in the context, say clearly that you don't have "
    "enough information in the provided documents."
)


def _clean_text(text: str) -> str:
    """Normalize whitespace and drop stray control characters."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_pages(pdf_path: Path) -> list[dict[str, Any]]:
    """Extract cleaned text per page from a PDF file."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    reader = PdfReader(str(path))
    pages: list[dict[str, Any]] = []
    for index, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = _clean_text(raw_text)
        if cleaned:
            pages.append(
                {
                    "page": index,
                    "source": path.name,
                    "text": cleaned,
                }
            )
    return pages


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping character chunks aligned to word boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    cleaned = _clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    total_len = len(cleaned)

    while start < total_len:
        end = min(start + chunk_size, total_len)
        if end < total_len:
            boundary = cleaned.rfind(" ", start, end)
            if boundary > start + chunk_size // 2:
                end = boundary

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= total_len:
            break
        next_start = max(end - chunk_overlap, start + 1)
        space_after = cleaned.find(" ", next_start)
        if space_after != -1 and space_after < end:
            next_start = space_after + 1
        start = next_start

    return chunks


class THURAGEngine:
    """Self-contained RAG pipeline backed by local ChromaDB and Groq API."""

    def __init__(
        self,
        chroma_dir: Path = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
        embedding_model: str = EMBEDDING_MODEL,
        groq_api_key: str = GROQ_API_KEY,
        groq_base_url: str = GROQ_BASE_URL,
        groq_model: str = GROQ_MODEL,
    ) -> None:
        self.chroma_dir = Path(chroma_dir)
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model
        self.groq_api_key = groq_api_key.strip()
        self.groq_base_url = groq_base_url.rstrip("/")
        self.groq_model = groq_model.strip()

        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self._collection = self._get_or_create_collection()
        self._embedder: SentenceTransformer | None = None

    def _get_or_create_collection(self):
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    def has_groq_api_key(self) -> bool:
        return bool(self.groq_api_key)

    def status(self) -> dict[str, Any]:
        return {
            "collection": self.collection_name,
            "indexed_chunks": self._collection.count(),
            "embedding_model": self.embedding_model_name,
            "llm_provider": "groq",
            "groq_model": self.groq_model,
            "groq_api_key_set": self.has_groq_api_key(),
        }

    def ingest_pdf(
        self,
        pdf_path: Path | str,
        reset: bool = False,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ) -> dict[str, Any]:
        """Extract, chunk, embed, and store a PDF in the local ChromaDB index."""
        path = Path(pdf_path)
        pages = extract_pdf_pages(path)

        if reset:
            self._client.delete_collection(self.collection_name)
            self._collection = self._get_or_create_collection()

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for page_data in pages:
            page_chunks = chunk_text(
                page_data["text"],
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            for idx, chunk in enumerate(page_chunks, start=1):
                chunk_id = f"{path.stem}_p{page_data['page']}_c{idx}"
                ids.append(chunk_id)
                documents.append(chunk)
                metadatas.append(
                    {
                        "source": page_data["source"],
                        "page": page_data["page"],
                        "chunk_index": idx,
                    }
                )

        if documents:
            embeddings = self.embedder.encode(
                documents, normalize_embeddings=True
            ).tolist()
            self._collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )

        return {
            "source": path.name,
            "pages_processed": len(pages),
            "chunks_indexed": len(documents),
            "total_indexed_chunks": self._collection.count(),
        }

    def retrieve(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        """Return top-k relevant chunks with metadata and similarity score."""
        total = self._collection.count()
        if total == 0:
            return []

        k = max(1, min(top_k, total))
        query_embedding = self.embedder.encode(
            [query], normalize_embeddings=True
        ).tolist()

        results = self._collection.query(
            query_embeddings=query_embedding,
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        passages: list[dict[str, Any]] = []
        for doc, meta, dist in zip(docs, metas, distances):
            similarity = round(max(0.0, 1.0 - float(dist)), 4)
            passages.append(
                {
                    "text": doc,
                    "source": meta.get("source", "unknown"),
                    "page": meta.get("page", 0),
                    "score": similarity,
                }
            )
        return passages

    def _build_user_prompt(self, query: str, contexts: list[dict[str, Any]]) -> str:
        formatted = [
            f"[Source: {item['source']}, Page {item['page']}]\n{item['text']}"
            for item in contexts
        ]
        context_block = "\n\n---\n\n".join(formatted)
        return f"Context:\n{context_block}\n\nQuestion: {query}\n\nAnswer:"

    def generate_answer(
        self,
        query: str,
        contexts: list[dict[str, Any]],
        model: str | None = None,
        timeout: float = 60.0,
    ) -> str:
        """Generate a grounded answer using Groq's OpenAI-compatible chat endpoint."""
        if not contexts:
            return (
                "No documents are indexed yet. Upload or ingest "
                "'Tips Hindawi University Info.pdf' first."
            )

        if not self.groq_api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Export it in your environment before "
                "running (for example: `set GROQ_API_KEY=gsk_...` on Windows)."
            )

        selected_model = (model or self.groq_model).strip()
        payload = {
            "model": selected_model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self._build_user_prompt(query, contexts)},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.groq_api_key}",
            "Content-Type": "application/json",
        }

        try:
            response = requests.post(
                f"{self.groq_base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=timeout,
            )
            response.raise_for_status()
            data = response.json()
            choices = data.get("choices", [])
            if not choices:
                return ""
            return choices[0].get("message", {}).get("content", "").strip()
        except requests.HTTPError as exc:
            detail = response.text
            try:
                detail = response.json().get("error", {}).get("message", detail)
            except ValueError:
                pass
            raise RuntimeError(
                f"Groq API error ({response.status_code}): {detail}"
            ) from exc
        except requests.RequestException as exc:
            raise RuntimeError(f"Groq request failed: {exc}") from exc

    def ask(
        self,
        query: str,
        top_k: int = 4,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Full RAG cycle: retrieve relevant passages and generate an answer."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Question cannot be empty.")

        contexts = self.retrieve(cleaned_query, top_k=top_k)
        answer = self.generate_answer(cleaned_query, contexts, model=model)
        return {
            "question": cleaned_query,
            "answer": answer,
            "model": (model or self.groq_model).strip(),
            "sources": contexts,
        }


if __name__ == "__main__":
    engine = THURAGEngine()
    if DEFAULT_PDF_PATH.exists() and engine.status()["indexed_chunks"] == 0:
        stats = engine.ingest_pdf(DEFAULT_PDF_PATH, reset=True)
        print("Ingested:", stats)

    test_question = "What are the annual tuition fees and scholarship options at THU?"
    print("\nQuestion:", test_question)
    result = engine.ask(test_question, top_k=3)
    print("\nAnswer:\n", result["answer"])
    print("\nSources:")
    for src in result["sources"]:
        print(f"- {src['source']} (Page {src['page']}, score={src['score']})")