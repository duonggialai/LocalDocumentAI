# Local Document AI

A local RAG application for asking questions about PDFs, built with React, FastAPI, ChromaDB, and Qwen2.5 through Ollama. It handles three distinct needs: finding evidence for specific questions, listing a document's full structure, and summarizing long documents by chapter.

![Interface preview with a sample document](assets/ui-preview.svg)

![Local Document AI architecture](assets/architecture.svg)

## Technical highlights

The PDF ingestion pipeline uses PyMuPDF to extract text and outlines, generates embeddings with `intfloat/multilingual-e5-small`, and stores them in ChromaDB. Content queries combine semantic search and BM25 with weighted reciprocal rank fusion (RRF). A query router sends outline questions to PDF metadata and whole-document summary requests to a chapter-by-chapter summarization pipeline with a SQLite cache. Qwen2.5 3B receives context selected for the question type, and the application shows source documents and page numbers for review.

## Features

- Upload text-based PDFs up to **40 MiB per file** and index them in the background.
- Answer specific questions with hybrid RAG: E5 + BM25 + weighted RRF, selecting up to 8 chunks for Qwen (`temperature=0.2`).
- List chapters and sections from PDF bookmarks or inferred headings, with page numbers and without an 8-chunk limit.
- Summarize long documents by chapter and cache chapter summaries in SQLite.
- Choose Auto, Document Only, Document + AI, or AI Knowledge. Additional AI knowledge is kept separate from PDF content.
- Review citations by PDF name and page; keep chat history locally.

## Requirements

- Windows and PowerShell (the commands below target Windows).
- Python 3.11+ with `py` or `python` on PATH; Node.js 20.19+ or 22.12+ and npm.
- [Ollama](https://ollama.com/download) running locally with `qwen2.5:3b`.
- Enough disk space and memory for the E5 model, Ollama, and your documents. The first run downloads E5 from Hugging Face; after it is cached, PDF processing and question answering run locally.

## Quick start

Clone the repository and open PowerShell in its root directory:

```powershell
git clone https://github.com/duonggialai/LocalDocumentAI.git
cd LocalDocumentAI
```

Download Qwen once:

```powershell
ollama pull qwen2.5:3b
```

Terminal 1 — backend:

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements_phase5.txt
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Terminal 2 — frontend (start again from the repository root):

```powershell
cd frontend
npm ci
npm run dev
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). FastAPI's interactive API documentation is at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Keep both terminals running, along with Ollama. `npm ci` uses the committed `package-lock.json`.

## Usage

Select or upload a PDF in the sidebar, wait for indexing to finish, and ask questions such as “What does chapter 3 cover?”, “What are the main chapters in this document?”, or “Summarize the entire document.” Open the sources to inspect the retrieved text and PDF pages. For general questions without a PDF, select AI Knowledge.

| Question type | Processing path |
|---|---|
| Specific PDF content | Hybrid RAG → up to 8 chunks → Qwen with PDF sources. |
| Chapters, outline, or structure | Read the PDF outline and return all matching entries. |
| Whole-document summary | Summarize chapters as needed → cache in SQLite → synthesize with Qwen. |
| General AI knowledge | Ask Qwen directly without PDF sources. |

The router relies on question patterns defined in code; differently phrased questions may fall back to ordinary RAG. Citation validation checks that a source ID exists in the supplied context, but does not verify that each claim is supported by the cited page. Chapter summaries use bounded text samples from pages, so check the original PDF when accuracy matters.

## Repository layout

```text
backend/   FastAPI, PDF processing, retrieval, chat, tests
frontend/  React, Vite, UI, and package-lock.json
assets/    README illustrations
data/      Local runtime data, ignored by Git
```

See the [backend guide](backend/README.md) for the API, environment variables, and tests, and the [frontend guide](frontend/README.md) for build steps, the proxy, and troubleshooting.

## Testing

From `backend/`, run `.\.venv\Scripts\python.exe -m pytest tests -q`. From `frontend/`, run `npm run build`.

Automated tests cover the API, router, citations, and cache using mocks. They do not measure answer accuracy on real PDFs or Qwen's answer quality. Evaluate answers against your own documents before relying on them.

## Data, privacy, and limitations

`data/raw/` stores PDFs, `data/chroma_e5_small/` stores the vector index, and `data/chat_history.sqlite3` stores chat history and chapter summaries. `.gitignore` excludes the contents of `data/` (except `.gitkeep`), `.venv`, `node_modules`, build output, and `.env` files. Review staged files with `git diff --cached --name-only` before committing.

This is a **single-user, local** application bound to `127.0.0.1`; it has no accounts or HTTPS. It supports text-based PDFs; scanned PDFs and complex tables or figures are not fully handled because OCR is not implemented. Indexing jobs live in memory and may be lost if the backend stops; upload the PDF again to retry. Chat history is stored but is not used as conversational context for follow-up questions.

## License

This repository does not currently include a `LICENSE` file. The owner can add an appropriate license if they want others to use or contribute to the project.
