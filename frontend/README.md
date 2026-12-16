# Frontend

The React + Vite interface for Local Document AI. See the [project README](../README.md) to set up the backend and Ollama first.

## Run locally

Requires Node.js 20.19+ or 22.12+ and npm. Open PowerShell in `frontend/`:

```powershell
npm ci
npm run dev
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). Vite proxies `/api` to FastAPI at `127.0.0.1:8000`; port 5173 is fixed in `vite.config.js`.

## User experience

The sidebar lets users select or upload a PDF and shows its page count. The question input offers four modes: Auto, Document Only, Document + AI, and AI Knowledge. Answers include PDF sources and links to the relevant pages. Uploads run in the background, with a short status message while a document is being prepared. Query routing and retrieval run in the backend.

![Application flow and four answer paths](../assets/architecture.svg)

## Build

```powershell
npm run build
npm run preview
```

Build output goes to `dist/`, which Git ignores. The preview still needs the backend on port 8000; the frontend has no independent API.

## Structure

| File | Role |
|---|---|
| `src/App.jsx` | Document selection, chat, sources, uploads, and answer modes. |
| `src/api.js` | `fetch` helpers and API error messages. |
| `src/style.css` | Responsive interface styling. |
| `vite.config.js` | Host, port, and API proxy. |

If documents do not load, check `http://127.0.0.1:8000/api/health` and the backend terminal. If Vite warns about the Node version, upgrade Node to one of the supported versions above. PDFs larger than 40 MiB are rejected by both the interface and the API.
