# Backend

FastAPI handles PDF uploads, indexing, chat, and history. See the [project README](../README.md) for system requirements and instructions to run the full application.

## Setup from a fresh checkout

Run these commands in `backend/` with PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements_phase5.txt
ollama pull qwen2.5:3b
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

`requirements_phase5.txt` includes runtime and test dependencies. E5 (`intfloat/multilingual-e5-small`) is downloaded and cached on first use. The backend does not require an external API token to generate answers.

## API

Interactive API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | GET | Report Chroma status and embedding configuration. |
| `/api/documents` | GET | List indexed PDFs. |
| `/api/documents` | POST | Upload multipart field `file` (PDF ≤40 MiB); return `202` and a job ID. |
| `/api/jobs/{job_id}` | GET | Check indexing status. |
| `/api/documents/{id}/file` | GET | Open the original PDF if it is still stored locally. |
| `/api/documents/{id}/outline` | GET | Return the PDF outline with levels, titles, and pages. |
| `/api/documents/{id}` | DELETE | Delete the index, cache, history, and web-uploaded PDF. |
| `/api/chat` | POST | Route a question and return an answer. |
| `/api/history/{id}` | GET, DELETE | Read or clear a document's chat history. |

Example PDF chat request (replace the sample ID with an `id` from `GET /api/documents`):

```json
{
  "document_id": "0123456789ab",
  "question": "What are the main chapters in this document?",
  "mode": "auto",
  "lexical_weight": 0.8
}
```

`mode` accepts `auto`, `document_only`, `hybrid_learning`, or `ai_knowledge`. AI Knowledge can omit `document_id`. PDF content chat retrieves 10 candidates, selects up to 8 chunks (800 characters per chunk), and uses `temperature=0.2`. Outline questions use the outline, while whole-document summaries use cached chapter summaries; those paths do not apply the 8-chunk limit.

## Storage and configuration

- Vector index: `../data/chroma_e5_small/` (ChromaDB).
- Uploaded PDFs: `../data/raw/`; optional extracted JSON: `../data/processed/`.
- History, outlines, and chapter summaries: `../data/chat_history.sqlite3`.
- One upload-indexing worker; at most three running or queued jobs, with status held in memory.

Set environment variables in the terminal **before** starting Uvicorn; the app does not automatically load a `.env` file:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama server URL. |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Answer-generation model. |
| `EMBEDDING_DEVICE` | `auto` | Use `cuda` when PyTorch detects a GPU; otherwise use CPU. |
| `EMBEDDING_BATCH_SIZE` | 16 GPU / 8 CPU | Number of chunks embedded per batch. |
| `SAVE_PROCESSED_JSON` | `0` | Set to `1` to save page/chunk JSON for debugging. |

Run one Uvicorn worker to avoid loading multiple model copies into RAM or VRAM. If GPU memory is insufficient, try `EMBEDDING_DEVICE=cpu`.

## CLI and tests

The scripts `process_pdf.py`, `build_index.py`, `search_index.py`, `hybrid_search.py`, and `rag_chat.py` allow testing individual steps outside the web app. CLI arguments may differ from the web configuration.

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe rag_chat.py --query "What does this document say about RAG?" --dry-run
```

The test suite includes 1,000 routing/citation variants and integration tests with mocks. Passing tests do not establish semantic accuracy on real PDFs. Source content comes from PDF metadata; the citation filter only checks whether a source ID exists, so users should inspect the original page.

## Troubleshooting

- `ModuleNotFoundError`: install requirements into `backend/.venv` and run commands from `backend/`.
- `/api/health` returns 503: inspect `data/chroma_e5_small/` and Chroma logs before changing the index.
- Ollama connection error: start Ollama, run `ollama list`, and confirm `qwen2.5:3b` is available.
- Scanned PDF yields no text: OCR is not currently implemented.
