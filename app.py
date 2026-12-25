"""
Streamlit UI for the Tips Hindawi University (THU) RAG system (Groq LLM).

Connects to server.py over localhost (http://127.0.0.1:8000) or via an
ngrok HTTPS URL.

Run:
  streamlit run app.py
"""

from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st

DEFAULT_API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")

SAMPLE_QUESTIONS = [
    #"What are the annual tuition fees and scholarships?",
    #"Who is the President and what are the main faculties?",
    #"Tell me about THU's research budget and solar project.",
    #"What student housing options are available?",
    "Where is Tips Hindawi University located?",
    "Does the university offer online programs?",
    "Is there financial aid for international students?",
    "What languages are used for instruction?",
]

st.set_page_config(
    page_title="THU RAG Assistant",
    page_icon="🎓",
    layout="wide",
)

# Dark-mode safe styling using Streamlit native theme variables
st.markdown(
    """
    <style>
      .thu-source-meta {
        font-size: 0.82rem;
        color: var(--text-color);
        opacity: 0.78;
        margin-bottom: 0.25rem;
      }
      .thu-source-box {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 0.5rem;
        padding: 0.65rem 0.85rem;
        margin-bottom: 0.5rem;
        font-size: 0.9rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_headers() -> dict[str, str]:
    """Include header to skip ngrok's free-tier browser warning page."""
    return {"ngrok-skip-browser-warning": "true"}


def check_health(base_url: str) -> tuple[bool, dict[str, Any] | str]:
    try:
        response = requests.get(
            f"{base_url}/health",
            headers=api_headers(),
            timeout=10,
        )
        response.raise_for_status()
        return True, response.json()
    except requests.RequestException as exc:
        return False, str(exc)


def query_server(
    base_url: str,
    question: str,
    top_k: int,
    model_override: str,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"question": question, "top_k": top_k}
    if model_override.strip():
        payload["model"] = model_override.strip()

    response = requests.post(
        f"{base_url}/ask",
        json=payload,
        headers=api_headers(),
        timeout=120,
    )
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"Server error ({response.status_code}): {detail}")
    return response.json()


def upload_pdf(base_url: str, uploaded_file: Any, reset_index: bool) -> dict[str, Any]:
    files = {
        "file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")
    }
    data = {"reset": str(reset_index).lower()}
    response = requests.post(
        f"{base_url}/ingest",
        files=files,
        data=data,
        headers=api_headers(),
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


def render_sources(sources: list[dict[str, Any]], latency_ms: int | None = None) -> None:
    if not sources:
        return
    label = f"Retrieved Sources ({len(sources)})"
    if latency_ms is not None:
        label += f" · {latency_ms} ms"
    with st.expander(label, expanded=False):
        for idx, item in enumerate(sources, start=1):
            st.markdown(
                f"""
                <div class="thu-source-box">
                  <div class="thu-source-meta">
                    <strong>#{idx}</strong> · {item.get('source', 'unknown')} ·
                    Page {item.get('page', '?')} ·
                    Similarity score: {item.get('score', 0):.2f}
                  </div>
                  <div>{item.get('text', '')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


init_session_state()

with st.sidebar:
    st.header("Connection")
    raw_url = st.text_input(
        "API Server URL",
        value=DEFAULT_API_URL,
        help="Use http://127.0.0.1:8000 locally or your https://...ngrok-free.app URL.",
    )
    api_url = raw_url.strip().rstrip("/")

    if st.button("Check Server Status", use_container_width=True):
        ok, info = check_health(api_url)
        if ok and isinstance(info, dict):
            st.success(f"Connected · {info.get('indexed_chunks', 0)} chunks indexed")
            st.caption(
                f"Model: `{info.get('groq_model')}` · "
                f"Groq key set: `{info.get('groq_api_key_set')}`"
            )
        else:
            st.error(f"Unable to reach server: {info}")

    st.divider()
    st.header("RAG Settings")
    top_k = st.slider(
        "Retrieved passages",
        min_value=1,
        max_value=8,
        value=4,
        help="How many matching chunks to pull from ChromaDB for each question.",
    )
    model_override = st.text_input(
        "Groq Model (optional override)",
        value="",
        placeholder="e.g. llama-3.3-70b-versatile (blank = server default)",
    )

    st.divider()
    st.header("Documents")
    uploaded_pdf = st.file_uploader("Upload PDF to index", type=["pdf"])
    reset_index = st.checkbox("Replace existing index", value=False)
    if uploaded_pdf and st.button("Upload and Index", use_container_width=True):
        with st.spinner("Indexing PDF..."):
            try:
                stats = upload_pdf(api_url, uploaded_pdf, reset_index)
                st.success(
                    f"Indexed {stats.get('chunks_indexed', 0)} chunks from "
                    f"{stats.get('source', uploaded_pdf.name)}."
                )
            except requests.RequestException as exc:
                st.error(f"Upload failed: {exc}")

    st.divider()
    st.header("Quick Test Questions")
    for sample in SAMPLE_QUESTIONS:
        if st.button(sample, use_container_width=True):
            st.session_state.pending_question = sample

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.title("Tips Hindawi University — RAG Assistant")
st.caption(
    "Local ChromaDB retrieval with Groq inference, connected to your FastAPI server "
    "(directly or through ngrok)."
)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_sources(message.get("sources", []), message.get("latency_ms"))

chat_prompt = st.chat_input("Ask a question about Tips Hindawi University...")
active_prompt = chat_prompt or st.session_state.pending_question
if st.session_state.pending_question:
    st.session_state.pending_question = None

if active_prompt:
    st.session_state.messages.append({"role": "user", "content": active_prompt})
    with st.chat_message("user"):
        st.markdown(active_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            try:
                result = query_server(api_url, active_prompt, top_k, model_override)
                answer_text = result.get("answer", "")
                sources = result.get("sources", [])
                latency_ms = result.get("latency_ms")
                st.markdown(answer_text)
                render_sources(sources, latency_ms)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer_text,
                        "sources": sources,
                        "latency_ms": latency_ms,
                    }
                )
            except (requests.RequestException, RuntimeError) as exc:
                error_msg = f"Request failed: {exc}"
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg, "sources": []}
                )