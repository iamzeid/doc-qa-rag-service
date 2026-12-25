# THU RAG Lab

Local RAG setup built on the dummy Tips Hindawi University PDF (`Tips Hindawi University Info.pdf`). Retrieval stays local with ChromaDB and `sentence-transformers`, while generation runs through the Groq API. The backend is exposed with FastAPI (optionally tunneled over ngrok) and queried from a Streamlit UI.

## Files

- `rag.py` — PDF extraction (`pypdf`), chunking with overlap, persistent ChromaDB indexing, and Groq chat completion calls. Can also be run standalone for a quick terminal test.
- `server.py` — FastAPI server (`/health`, `/ask`, `/ingest`) that auto-indexes the PDF on startup if the DB is empty and can open an ngrok tunnel with `--ngrok`.
- `app.py` — Streamlit chat UI with server status check, `top_k` slider, optional model override, PDF upload, and expandable source citations.
- `Tips Hindawi University Info.pdf` — Sample dataset used for testing.

## Setup

```bash
pip install fastapi uvicorn pyngrok streamlit requests pypdf chromadb sentence-transformers
```

Set your Groq key (required before calling `/ask`):

```powershell
# PowerShell
$env:GROQ_API_KEY="gsk_your_key_here"
```

```bat
:: CMD
set GROQ_API_KEY=gsk_your_key_here
```

Optional environment variables:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Default Groq model used by the server |
| `PDF_PATH` | `./Tips Hindawi University Info.pdf` | PDF auto-indexed on startup |
| `CHROMA_DIR` | `./chroma_db` | Where ChromaDB stores vectors locally |
| `COLLECTION_NAME` | `thu_knowledge_base` | ChromaDB collection name |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model |
| `CHUNK_SIZE` | `700` | Characters per chunk |
| `CHUNK_OVERLAP` | `120` | Overlap between chunks |
| `NGROK_AUTHTOKEN` | *(unset)* | Passed to `pyngrok` at runtime if set |
| `RAG_API_URL` | `http://127.0.0.1:8000` | Default server URL in Streamlit |

## Running

Start the API server:

```bash
# Local only
python server.py --port 8000

# Local + ngrok public URL
python server.py --port 8000 --ngrok

# Force rebuild the ChromaDB index from scratch
python server.py --port 8000 --reset
```

In a second terminal, start the UI:

```bash
streamlit run app.py
```

If you used `--ngrok`, copy the `https://...` URL printed by `server.py` into **API Server URL** in the Streamlit sidebar and click **Check Server Status**.

To test just the RAG module without FastAPI or Streamlit:

```bash
python rag.py
```

## Endpoints

- `GET /health` — Returns indexed chunk count, active Groq model, and whether `GROQ_API_KEY` is set.
- `POST /ask` — Body: `{"question": "...", "top_k": 4, "model": null}`. Returns the answer, retrieved chunks with page numbers and cosine similarity scores, and latency in ms.
- `POST /ingest` — Multipart form upload for a PDF (`file`) plus optional `reset=true` to replace the current index. Calling it with no file re-indexes `PDF_PATH`.

## Notes

- **ngrok authtoken:** If your token is already saved in `ngrok.yml`, you don't need to set `NGROK_AUTHTOKEN`. `server.py` sets `conf.get_default().auth_token` in memory instead of calling `ngrok.set_auth_token()` because newer ngrok CLI versions print a message that makes `pyngrok` throw an error when the token already exists.
- **ngrok `bind_tls`:** `ngrok.connect(addr=port, proto="http")` is used without `bind_tls=True`, since newer ngrok agents reject the deprecated `schemes` field it generates.
- **ngrok warning page:** `app.py` sends `ngrok-skip-browser-warning: true` on all API requests so free-tier ngrok tunnels return JSON instead of an HTML interstitial.
- **First run:** Downloading `all-MiniLM-L6-v2` happens once on startup/first ingest and is cached locally after that.
