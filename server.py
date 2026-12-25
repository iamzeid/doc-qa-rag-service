"""
Local FastAPI server exposing the Tips Hindawi University RAG pipeline (Groq LLM).

Optionally opens an ngrok tunnel so Streamlit (local or remote) can reach
the server via a public HTTPS URL.

Run examples:
  set GROQ_API_KEY=gsk_...
  python server.py
  python server.py --port 8000 --ngrok
  python server.py --pdf "Tips Hindawi University Info.pdf" --reset
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag import DEFAULT_PDF_PATH, THURAGEngine

_engine: THURAGEngine | None = None
_startup_pdf: Path = DEFAULT_PDF_PATH
_startup_reset: bool = False


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question for RAG.")
    top_k: int = Field(default=4, ge=1, le=10, description="Chunks to retrieve.")
    model: str | None = Field(default=None, description="Optional Groq model override.")


class SourceChunk(BaseModel):
    text: str
    source: str
    page: int
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    model: str
    latency_ms: int
    sources: list[SourceChunk]


def get_engine() -> THURAGEngine:
    if _engine is None:
        raise HTTPException(status_code=503, detail="RAG engine is not initialized.")
    return _engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _engine
    _engine = THURAGEngine()

    if not _engine.has_groq_api_key():
        print(
            "[startup] WARNING: GROQ_API_KEY is not set. "
            "Set it before calling /ask."
        )

    if _startup_pdf.exists() and (
        _startup_reset or _engine.status()["indexed_chunks"] == 0
    ):
        stats = _engine.ingest_pdf(_startup_pdf, reset=_startup_reset)
        print(f"[startup] Indexed {stats['chunks_indexed']} chunks from {stats['source']}")
    else:
        count = _engine.status()["indexed_chunks"]
        print(f"[startup] Ready with {count} existing indexed chunks.")

    yield


app = FastAPI(
    title="Tips Hindawi University RAG Server",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    engine = get_engine()
    return {"status": "ok", **engine.status()}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    engine = get_engine()
    start = time.perf_counter()
    try:
        result = engine.ask(
            query=request.question,
            top_k=request.top_k,
            model=request.model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    latency_ms = int((time.perf_counter() - start) * 1000)
    return AskResponse(**result, latency_ms=latency_ms)


@app.post("/ingest")
async def ingest(
    file: UploadFile | None = File(default=None),
    reset: bool = Form(default=False),
) -> dict[str, Any]:
    engine = get_engine()

    if file is None:
        if not _startup_pdf.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Default PDF not found at {_startup_pdf}",
            )
        return engine.ingest_pdf(_startup_pdf, reset=reset)

    filename = Path(file.filename or "uploaded.pdf").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    contents = await file.read()
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / filename
        tmp_path.write_bytes(contents)
        stats = engine.ingest_pdf(tmp_path, reset=reset)

    return stats


def start_ngrok_tunnel(port: int) -> Any:
    """Open an ngrok HTTP tunnel pointing to the local FastAPI port."""
    try:
        from pyngrok import conf, ngrok
    except ImportError as exc:
        raise RuntimeError(
            "pyngrok is not installed. Run: pip install pyngrok"
        ) from exc

    auth_token = os.getenv("NGROK_AUTHTOKEN", "").strip()
    if auth_token:
        # Pass token to the runtime config directly to avoid pyngrok failing
        # when ngrok.yml already contains an authtoken.
        conf.get_default().auth_token = auth_token

    tunnel = ngrok.connect(addr=port, proto="http")
    print(f"\n[ngrok] Public URL: {tunnel.public_url}")
    print("[ngrok] Paste this URL into Streamlit's sidebar 'API Server URL' field.\n")
    return tunnel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local THU RAG FastAPI server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host address.")
    parser.add_argument("--port", type=int, default=8000, help="Bind port number.")
    parser.add_argument(
        "--ngrok",
        action="store_true",
        help="Expose the local server via an ngrok HTTPS tunnel.",
    )
    parser.add_argument(
        "--pdf",
        default=str(DEFAULT_PDF_PATH),
        help="Path to the PDF to auto-index at startup.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Rebuild the vector index from scratch on startup.",
    )
    return parser.parse_args()


def main() -> None:
    global _startup_pdf, _startup_reset
    args = parse_args()
    _startup_pdf = Path(args.pdf)
    _startup_reset = args.reset

    tunnel = None
    try:
        if args.ngrok:
            tunnel = start_ngrok_tunnel(args.port)
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        if tunnel is not None:
            from pyngrok import ngrok

            ngrok.disconnect(tunnel.public_url)
            ngrok.kill()


if __name__ == "__main__":
    main()