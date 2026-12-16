"""Local Document AI — Phase 5 FastAPI local-only MVP.

Reuses the same process_pdf.py / hybrid_search.py / rag_chat.py pipeline.
Run from backend: python -m uvicorn api:app --host 127.0.0.1 --port 8000
One worker recommended: a lock serializes embedding, indexing, retrieval and LLM.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha1
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
from time import perf_counter
from typing import Literal
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from process_pdf import (extract_document_outline, extract_pages, get_document_id,
                         split_into_chunks, save_json)
from hybrid_search import MODEL_NAME, COLLECTION_NAME, retrieve
from rag_chat import (SYSTEM_PROMPT, HYBRID_SYSTEM_PROMPT, KNOWLEDGE_SYSTEM_PROMPT,
                      SECTION_SUMMARY_SYSTEM_PROMPT, HIERARCHICAL_SUMMARY_SYSTEM_PROMPT,
                      REFUSAL, build_context, build_user_prompt, build_hybrid_user_prompt,
                      build_knowledge_prompt, build_section_summary_prompt,
                      build_hierarchical_summary_prompt,
                      cited_source_numbers, sanitize_document_answer, CITATION_PATTERN)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW_DIR = DATA / "raw"
PROCESSED_DIR = DATA / "processed"
CHROMA_DIR = DATA / "chroma_e5_small"
HISTORY_DB = DATA / "chat_history.sqlite3"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
MAX_UPLOAD_BYTES = 40 * 1024 * 1024
# Fixed local-learning defaults. Eight shorter chunks preserve coverage while
# staying inside Qwen's 4096-token context on the target laptop.
CHAT_TOP_K = 8
CHAT_CANDIDATE_K = 10
CHAT_TEMPERATURE = 0.20
CHAT_CHARS_PER_CHUNK = 800
CHAT_CONTEXT_CHARS = CHAT_TOP_K * CHAT_CHARS_PER_CHUNK
CHAT_NUM_PREDICT = 320
SECTION_SUMMARY_NUM_PREDICT = 140
HIERARCHICAL_SUMMARY_NUM_PREDICT = 360
HIERARCHICAL_CONTEXT_CHARS = 6_400
# Local desktop MVP. One process / worker only; no remote access/auth.
MODEL_LOCK = threading.RLock()
JOB_LOCK = threading.RLock()
# One ingestion worker keeps the 8 GB RAM / 4 GB VRAM target predictable.  Uploads
# are still accepted quickly and wait in this small in-memory queue.
INDEX_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="document-index")
MAX_ACTIVE_JOBS = 3
JOBS: dict[str, "IndexJob"] = {}


def _env_flag(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().casefold() in {"1", "true", "yes", "on"}


def _embedding_device() -> str:
    """Prefer the local GPU when it is usable, but always work on CPU."""
    configured = os.getenv("EMBEDDING_DEVICE", "auto").strip().casefold()
    if configured != "auto":
        return configured
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _embedding_batch_size() -> int:
    default = 16 if _embedding_device() == "cuda" else 8
    try:
        return max(1, min(int(os.getenv("EMBEDDING_BATCH_SIZE", str(default))), 64))
    except ValueError:
        return default


# Processed JSON is valuable for debugging, but duplicating every extracted page and
# chunk is unnecessary in normal web use.  Enable it explicitly when investigating a
# document pipeline issue.
SAVE_PROCESSED_JSON = _env_flag("SAVE_PROCESSED_JSON")


@dataclass
class IndexJob:
    id: str
    filename: str
    status: str = "queued"  # queued | processing | completed | failed
    stage: str = "Đang chờ xử lý"
    progress: int = 0
    document_id: str | None = None
    result: dict | None = None
    error: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: str | None = None
    completed_at: str | None = None

app = FastAPI(title="Local Document AI API", version="0.5.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    document_id: str | None = Field(default=None, min_length=12, max_length=64)
    question: str = Field(min_length=1, max_length=2000)
    lexical_weight: float = Field(default=0.80, ge=0, le=1)
    mode: Literal["auto", "document_only", "hybrid_learning", "ai_knowledge"] = "auto"


def route_query(question: str, requested_mode: str) -> str:
    """Choose the safest useful pipeline without an extra LLM classification call."""
    if requested_mode != "auto":
        return requested_mode
    normalized = " ".join(question.casefold().split())
    document_cues = ("theo tài liệu", "trong tài liệu", "trang nào", "tài liệu nói",
                     "tác giả", "nguồn nào", "pdf")
    knowledge_cues = ("không cần tài liệu", "không theo tài liệu", "kiến thức chung")
    hybrid_cues = ("giải thích thêm", "mở rộng", "ví dụ thực tế", "dễ hiểu hơn")
    # An explicit instruction not to use the PDF must win even when the user
    # also mentions it, e.g. “không cần tài liệu, tài liệu nói gì về…”.
    if any(cue in normalized for cue in knowledge_cues):
        return "ai_knowledge"
    if any(cue in normalized for cue in document_cues):
        return "document_only"
    if any(cue in normalized for cue in hybrid_cues):
        return "hybrid_learning"
    # Conservative default: never mix model knowledge into a normal document QA.
    return "document_only"


def route_document_task(question: str) -> str:
    """Route document-wide structural questions away from Top-K RAG."""
    normalized = " ".join(question.casefold().split())
    summary_patterns = (
        r"\btóm\s+tắt\s+(?:toàn\s+bộ\s+)?(?:tài\s+liệu|pdf|văn\s+bản)\b",
        r"\btom\s+tat\s+(?:toan\s+bo\s+)?(?:tai\s+lieu|pdf|van\s+ban)\b",
        r"\btóm\s+tắt\s+nội\s+dung\s+chính(?:\s+của\s+(?:tài\s+liệu|pdf|văn\s+bản))?\b",
        r"\btom\s+tat\s+noi\s+dung\s+chinh(?:\s+cua\s+(?:tai\s+lieu|pdf|van\s+ban))?\b",
        r"\btổng\s+quan\s+(?:toàn\s+bộ\s+)?(?:tài\s+liệu|pdf|văn\s+bản)\b",
        r"\btong\s+quan\s+(?:toan\s+bo\s+)?(?:tai\s+lieu|pdf|van\s+ban)\b",
    )
    outline_patterns = (
        r"\bmục\s+lục\b", r"\bmuc\s+luc\b",
        r"\b(?:các|những)\s+chương\b", r"\b(?:cac|nhung)\s+chuong\b",
        r"\bchương\s+chính\b", r"\bchuong\s+chinh\b",
        r"\b(?:bao\s+nhiêu|mấy)\s+chương\b", r"\b(?:bao\s+nhieu|may)\s+chuong\b",
        r"\bdanh\s+sách\s+chương\b", r"\bdanh\s+sach\s+chuong\b",
        r"\bcấu\s+trúc\s+(?:của\s+)?(?:tài\s+liệu|pdf|văn\s+bản)\b",
        r"\bcau\s+truc\s+(?:cua\s+)?(?:tai\s+lieu|pdf|van\s+ban)\b",
        r"\bcác\s+phần\s+(?:chính|của\s+(?:tài\s+liệu|pdf|văn\s+bản))\b",
        r"\bcac\s+phan\s+(?:chinh|cua\s+(?:tai\s+lieu|pdf|van\s+ban))\b",
        r"\b(?:tài\s+liệu|pdf|văn\s+bản)(?:\s+này)?\s+(?:gồm|có)\s+(?:các|những)\s+phần\b",
        r"\b(?:tai\s+lieu|pdf|van\s+ban)(?:\s+nay)?\s+(?:gom|co)\s+(?:cac|nhung)\s+phan\b",
    )
    if any(re.search(pattern, normalized) for pattern in summary_patterns):
        return "hierarchical_summary"
    return "document_outline" if any(re.search(pattern, normalized) for pattern in outline_patterns) else "rag"


def outline_scope(question: str) -> str:
    """Return all levels for TOC requests; otherwise list only main chapters."""
    normalized = " ".join(question.casefold().split())
    full_cues = ("mục lục", "muc luc", "cấu trúc", "cau truc", "các mục", "cac muc")
    return "full" if any(cue in normalized for cue in full_cues) else "top_level"


def answer_token_limit(question: str) -> int:
    """Keep broad overview answers concise so Qwen does not loop over terms."""
    normalized = " ".join(question.casefold().split())
    overview_cues = ("khái niệm", "khai niem", "tổng quan", "tong quan",
                     "tóm tắt", "tom tat", "nội dung chính", "noi dung chinh",
                     "chủ đề chính", "chu de chinh")
    return 220 if any(cue in normalized for cue in overview_cues) else CHAT_NUM_PREDICT


def _job_payload(job: IndexJob) -> dict:
    return {
        "id": job.id,
        "filename": job.filename,
        "status": job.status,
        "stage": job.stage,
        "progress": job.progress,
        "document_id": job.document_id,
        "result": job.result,
        "error": job.error,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "completed_at": job.completed_at,
    }


def _update_job(job_id: str, **changes) -> None:
    with JOB_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return
        for name, value in changes.items():
            setattr(job, name, value)


def _finish_job(job_id: str, *, result: dict | None = None, error: str | None = None) -> None:
    now = datetime.now(timezone.utc).isoformat()
    _update_job(
        job_id,
        status="failed" if error else "completed",
        stage="Xử lý thất bại" if error else "Hoàn tất lập chỉ mục",
        progress=100 if not error else 0,
        result=result,
        error=error,
        completed_at=now,
    )


def _new_job(filename: str) -> IndexJob:
    with JOB_LOCK:
        active = sum(job.status in {"queued", "processing"} for job in JOBS.values())
        if active >= MAX_ACTIVE_JOBS:
            raise HTTPException(429, "Đang có quá nhiều tài liệu chờ xử lý. Hãy chờ một tác vụ hoàn tất.")
        # Keep recent job results for the browser. Jobs are intentionally ephemeral:
        # document data itself remains in ChromaDB/SQLite across a server restart.
        if len(JOBS) >= 100:
            completed = [job_id for job_id, job in JOBS.items()
                         if job.status in {"completed", "failed"}]
            for job_id in completed[: max(0, len(JOBS) - 99)]:
                JOBS.pop(job_id, None)
        job = IndexJob(id=uuid4().hex, filename=filename)
        JOBS[job.id] = job
        return job


def db_connect():
    DATA.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(HISTORY_DB), timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("""CREATE TABLE IF NOT EXISTS messages (
        id TEXT PRIMARY KEY, document_id TEXT NOT NULL,
        question TEXT NOT NULL, answer TEXT NOT NULL,
        sources TEXT NOT NULL, created_at TEXT NOT NULL
    )""")
    con.execute("""CREATE TABLE IF NOT EXISTS uploads (
        document_id TEXT PRIMARY KEY, filename TEXT NOT NULL,
        stored_name TEXT NOT NULL
    )""")
    con.execute("""CREATE TABLE IF NOT EXISTS document_outlines (
        document_id TEXT PRIMARY KEY, outline_json TEXT NOT NULL,
        method TEXT NOT NULL, created_at TEXT NOT NULL
    )""")
    con.execute("""CREATE TABLE IF NOT EXISTS section_summaries (
        document_id TEXT NOT NULL, section_id TEXT NOT NULL,
        title TEXT NOT NULL, start_page INTEGER NOT NULL, end_page INTEGER NOT NULL,
        summary TEXT NOT NULL, source_chunk_ids TEXT NOT NULL,
        model TEXT NOT NULL, created_at TEXT NOT NULL,
        PRIMARY KEY (document_id, section_id)
    )""")
    con.commit()
    return con


def _store_chat_result(result: dict) -> None:
    with db_connect() as con:
        con.execute(
            "INSERT INTO messages (id, document_id, question, answer, sources, created_at) VALUES (?,?,?,?,?,?)",
            (result["id"], result["document_id"] or "__ai_knowledge__", result["question"],
             result["answer"], json.dumps(result["sources"], ensure_ascii=False), result["created_at"]),
        )
        con.commit()


@lru_cache(maxsize=1)
def get_collection():
    # functools.lru_cache does not coalesce simultaneous first calls: two HTTP
    # requests may both execute this function before its result is cached.  The
    # Rust-backed Chroma client is not safe to initialise that way on Windows.
    # MODEL_LOCK is an RLock, so callers that already hold it remain safe.
    with MODEL_LOCK:
        import chromadb
        from chromadb.config import Settings
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(
            path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False)
        )
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME, metadata={"embedding_model": MODEL_NAME}
        )
        db_model = (collection.metadata or {}).get("embedding_model")
        if db_model and db_model != MODEL_NAME:
            raise RuntimeError(f"Embedding model mismatch: {db_model}")
        return collection


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME, device=_embedding_device())


@lru_cache(maxsize=1)
def get_ollama():
    from ollama import Client
    return Client(host=OLLAMA_URL, timeout=180.0)


def _doc_chunks(collection, document_id: str):
    return collection.get(
        where={"document_id": document_id}, include=["documents", "metadatas"]
    )


def _safe_name(name: str) -> str:
    # Strip both Unix and Windows path fragments. Only PDF is supported.
    name = (name or "document.pdf").replace("\\", "/").split("/")[-1]
    stem = re.sub(r"[^\w.\- ]", "_", Path(name).stem, flags=re.UNICODE).strip(" ._")[:90]
    return (stem or "document") + ".pdf"


def _doc_file(document_id: str, name: str | None):
    with db_connect() as con:
        row = con.execute("SELECT stored_name FROM uploads WHERE document_id=?", (document_id,)).fetchone()
    candidates = []
    if row:
        candidates.append(RAW_DIR / row["stored_name"])
    if name and name == Path(name).name and name == Path(name.replace("\\", "/")).name:
        candidates.append(RAW_DIR / name)  # pre-existing phase 2 document
    for path in candidates:
        # Never serve a DB-provided path that escapes the expected folder.
        if path.resolve().is_relative_to(RAW_DIR.resolve()) and path.is_file():
            return path
    return None


def _read_stored_outline(document_id: str) -> dict | None:
    with db_connect() as con:
        row = con.execute(
            "SELECT outline_json, method FROM document_outlines WHERE document_id=?", (document_id,)
        ).fetchone()
    if not row:
        return None
    try:
        entries = json.loads(row["outline_json"])
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(entries, list):
        return None
    return {"method": row["method"], "entries": entries}


def _store_outline(document_id: str, outline: dict) -> None:
    entries = outline.get("entries", [])
    with db_connect() as con:
        con.execute(
            "INSERT OR REPLACE INTO document_outlines (document_id, outline_json, method, created_at) "
            "VALUES (?,?,?,?)",
            (document_id, json.dumps(entries, ensure_ascii=False), outline.get("method", "unavailable"),
             datetime.now(timezone.utc).isoformat()),
        )
        con.commit()


def _ensure_document_outline(document_id: str, filename: str | None) -> dict:
    """Use stored outline, or backfill it from the original local PDF once."""
    stored = _read_stored_outline(document_id)
    if stored is not None:
        return stored
    path = _doc_file(document_id, filename)
    if not path:
        return {"method": "unavailable", "entries": []}
    try:
        outline = extract_document_outline(path)
    except Exception:
        return {"method": "unavailable", "entries": []}
    _store_outline(document_id, outline)
    return outline


def format_document_outline(outline: dict, scope: str) -> str:
    """Render deterministic PDF structure; never summarize it with an LLM."""
    entries = [entry for entry in outline.get("entries", [])
               if isinstance(entry, dict) and entry.get("title") and isinstance(entry.get("page"), int)]
    if not entries:
        return ("Tôi không tìm thấy mục lục hoặc heading đáng tin cậy trong PDF này. "
                "Bạn có thể hỏi về một trang/chủ đề cụ thể hoặc xem PDF gốc.")
    min_level = min(max(int(entry.get("level", 1)), 1) for entry in entries)
    shown = (entries if scope == "full" else
             [entry for entry in entries if max(int(entry.get("level", 1)), 1) == min_level])
    source_label = ("mục lục nhúng trong PDF" if outline.get("method") == "pdf_toc"
                    else "heading suy ra từ PDF (cần đối chiếu nếu thiếu mục)")
    title = "Mục lục tài liệu" if scope == "full" else "Các chương/phần chính của tài liệu"
    lines = [f"{title} — {source_label}:"]
    for entry in shown:
        level = max(int(entry.get("level", 1)), 1)
        indent = "  " * max(0, level - min_level) if scope == "full" else ""
        lines.append(f"{indent}- {entry['title']} — trang {entry['page']}")
    return "\n".join(lines)


def _hierarchy_sections(outline: dict, page_count: int) -> list[dict]:
    """Build top-level chapter ranges, with page windows as a transparent fallback."""
    entries = [entry for entry in outline.get("entries", [])
               if isinstance(entry, dict) and entry.get("title") and isinstance(entry.get("page"), int)]
    sections = []
    if entries:
        min_level = min(max(int(entry.get("level", 1)), 1) for entry in entries)
        top_entries = [entry for entry in entries if max(int(entry.get("level", 1)), 1) == min_level]
        ordered = sorted(enumerate(top_entries), key=lambda pair: (pair[1]["page"], pair[0]))
        for index, (_, entry) in enumerate(ordered):
            start_page = max(1, entry["page"])
            next_page = ordered[index + 1][1]["page"] if index + 1 < len(ordered) else page_count + 1
            end_page = max(start_page, min(page_count, next_page - 1))
            sections.append({"title": str(entry["title"]), "start_page": start_page, "end_page": end_page})
    elif page_count:
        # No reliable outline: cover every page in up to eight page ranges and
        # label them honestly rather than inventing chapters.
        block_size = max(1, (page_count + 7) // 8)
        for start_page in range(1, page_count + 1, block_size):
            end_page = min(page_count, start_page + block_size - 1)
            sections.append({"title": f"Nội dung trang {start_page}–{end_page}",
                             "start_page": start_page, "end_page": end_page})
    for section in sections:
        key = f"{section['title']}\0{section['start_page']}\0{section['end_page']}"
        section["id"] = sha1(key.encode("utf-8")).hexdigest()[:20]
    return sections


def _section_context(chunks, start_page: int, end_page: int, max_chars: int = 2_600) -> tuple[str, list[str]]:
    """Create a compact, page-distributed evidence sample for one chapter."""
    selected = [chunk for chunk in chunks
                if start_page <= int((chunk.meta or {}).get("page_number", 0)) <= end_page]
    selected.sort(key=lambda chunk: (int((chunk.meta or {}).get("page_number", 0)),
                                     int((chunk.meta or {}).get("chunk_index", 0))))
    parts, chunk_ids, per_page_chars = [], [], defaultdict(int)
    remaining = max_chars
    for chunk in selected:
        if remaining <= 0:
            break
        page = int((chunk.meta or {}).get("page_number", 0))
        page_remaining = 650 - per_page_chars[page]
        if page_remaining <= 0:
            continue
        text = (chunk.text or "").strip()
        if not text:
            continue
        excerpt = text[:min(len(text), page_remaining, remaining)]
        if not excerpt:
            continue
        parts.append(f"[Trang {page}] {excerpt}")
        chunk_ids.append(chunk.id)
        per_page_chars[page] += len(excerpt)
        remaining -= len(excerpt)
    return "\n\n".join(parts), chunk_ids


def _cached_section_summaries(document_id: str) -> dict[str, dict]:
    with db_connect() as con:
        rows = con.execute(
            "SELECT * FROM section_summaries WHERE document_id=?", (document_id,)
        ).fetchall()
    return {row["section_id"]: {
        "id": row["section_id"], "title": row["title"], "start_page": row["start_page"],
        "end_page": row["end_page"], "summary": row["summary"],
        "source_chunk_ids": json.loads(row["source_chunk_ids"]), "cached": True,
    } for row in rows}


def _store_section_summary(document_id: str, section: dict, summary: str,
                           source_chunk_ids: list[str]) -> dict:
    record = {**section, "summary": summary, "source_chunk_ids": source_chunk_ids, "cached": False}
    with db_connect() as con:
        con.execute(
            "INSERT OR REPLACE INTO section_summaries "
            "(document_id, section_id, title, start_page, end_page, summary, source_chunk_ids, model, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (document_id, section["id"], section["title"], section["start_page"], section["end_page"],
             summary, json.dumps(source_chunk_ids), OLLAMA_MODEL, datetime.now(timezone.utc).isoformat()),
        )
        con.commit()
    return record


def _ensure_section_summaries(document_id: str, chunks, outline: dict, page_count: int) -> list[dict]:
    """Lazily map every top-level chapter once and persist its short summary."""
    sections = _hierarchy_sections(outline, page_count)
    if not sections:
        return []
    cached = _cached_section_summaries(document_id)
    llm = None
    summaries = []
    for section in sections:
        if section["id"] in cached:
            summaries.append(cached[section["id"]])
            continue
        context, source_chunk_ids = _section_context(
            chunks, section["start_page"], section["end_page"]
        )
        if not context:
            summary = "Không trích xuất được đủ văn bản cho phần này."
        else:
            if llm is None:
                llm = get_ollama()
            try:
                reply = llm.chat(
                    model=OLLAMA_MODEL,
                    messages=[{"role": "system", "content": SECTION_SUMMARY_SYSTEM_PROMPT},
                              {"role": "user", "content": build_section_summary_prompt(
                                  section["title"], section["start_page"], section["end_page"], context)}],
                    options={"num_ctx": 4096, "num_predict": SECTION_SUMMARY_NUM_PREDICT,
                             "temperature": CHAT_TEMPERATURE},
                )
            except Exception as exc:
                raise HTTPException(503, "Không kết nối được Ollama khi tóm tắt các chương.") from exc
            # Intermediate summaries must not contain their own faux citation
            # namespace, which would confuse the document-level reducer.
            summary = CITATION_PATTERN.sub("", (reply.message.content or "").strip()).strip()
            if not summary:
                summary = "Mô hình không tạo được tóm tắt cho phần này."
        summaries.append(_store_section_summary(document_id, section, summary, source_chunk_ids))
    return summaries


def _hierarchical_context(summaries: list[dict], filename: str) -> tuple[str, list[dict]]:
    """Pack every chapter card into one bounded reducer context."""
    if not summaries:
        return "", []
    per_summary_chars = max(180, HIERARCHICAL_CONTEXT_CHARS // len(summaries))
    parts, sources = [], []
    for index, section in enumerate(summaries, start=1):
        summary = (section.get("summary") or "").strip()[:per_summary_chars]
        parts.append(
            f"[NGUỒN {index}] {section['title']} (trang {section['start_page']}–{section['end_page']})\n{summary}"
        )
        sources.append({
            "ref": index,
            "chunk_id": (section.get("source_chunk_ids") or [f"section_{section['id']}"])[0],
            "source": filename,
            "page_number": section["start_page"],
            "chars": len(summary),
            "truncated": len(summary) < len((section.get("summary") or "").strip()),
            "text": summary,
            "section_title": section["title"],
            "section_end_page": section["end_page"],
        })
    return "\n\n".join(parts), sources


def _documents(collection):
    data = collection.get(include=["metadatas"])
    grouped = {}
    for meta in data.get("metadatas", []):
        meta = meta or {}
        doc_id = meta.get("document_id")
        if not doc_id:
            continue
        row = grouped.setdefault(doc_id, {"id": doc_id, "filename": meta.get("source", "?"),
                                          "pages": set(), "chunk_count": 0})
        row["pages"].add(meta.get("page_number", 0))
        row["chunk_count"] += 1
    output = []
    for row in grouped.values():
        output.append({
            "id": row["id"], "filename": row["filename"],
            "page_count": max((x for x in row["pages"] if isinstance(x, int)), default=0),
            "chunk_count": row["chunk_count"],
            "pdf_available": _doc_file(row["id"], row["filename"]) is not None,
        })
    return sorted(output, key=lambda d: d["filename"].lower())


@app.get("/api/health")
def health():
    with MODEL_LOCK:
        try:
            count = get_collection().count()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Lỗi ChromaDB: {exc}")
    return {"status": "ok", "vectors": count, "llm": OLLAMA_MODEL,
            "embedding_device": _embedding_device(),
            "embedding_batch_size": _embedding_batch_size(),
            "message": "API hoạt động; chưa kiểm tra Ollama cho đến khi chat."}


@app.get("/api/documents")
def list_documents():
    with MODEL_LOCK:
        return {"documents": _documents(get_collection())}


def _index_document(job_id: str, incoming_path: Path, filename: str) -> None:
    """Run the expensive extraction/indexing work outside the request thread."""
    document_id: str | None = None
    final_path: Path | None = None
    indexed = False
    document_outline: dict = {"method": "unavailable", "entries": []}
    try:
        _update_job(job_id, status="processing", stage="Đang kiểm tra tài liệu", progress=3,
                    started_at=datetime.now(timezone.utc).isoformat())
        document_id = get_document_id(incoming_path)
        _update_job(job_id, document_id=document_id, stage="Đang kiểm tra dữ liệu đã có", progress=6)

        def reuse_existing(collection) -> dict | None:
            nonlocal final_path
            existing = _doc_chunks(collection, document_id)
            if not existing["ids"]:
                return None
            # A duplicate only needs its source PDF attached if the old index did
            # not retain it. This skips PDF extraction and embedding entirely.
            existing_name = (existing["metadatas"][0] or {}).get("source", filename)
            if _doc_file(document_id, existing_name) is None:
                stored_name = f"{document_id}_{filename}"
                final_path = RAW_DIR / stored_name
                incoming_path.replace(final_path)
                with db_connect() as con:
                    con.execute("INSERT OR REPLACE INTO uploads VALUES (?,?,?)",
                                (document_id, existing_name, stored_name))
                    con.commit()
            else:
                incoming_path.unlink(missing_ok=True)
            page_numbers = [(meta or {}).get("page_number") for meta in existing["metadatas"]]
            return {"document_id": document_id, "filename": existing_name,
                    "chunk_count": len(existing["ids"]),
                    "page_count": max((p for p in page_numbers if isinstance(p, int)), default=0),
                    "duplicate": True}

        # Do a quick first duplicate check before parsing pages. It is repeated
        # before upsert so two queued uploads of the same file cannot duplicate it.
        with MODEL_LOCK:
            duplicate = reuse_existing(get_collection())
        if duplicate:
            _finish_job(job_id, result=duplicate)
            return

        _update_job(job_id, stage="Đang đọc nội dung PDF", progress=10)
        try:
            pages = extract_pages(incoming_path)
        except Exception as exc:
            raise ValueError(f"Không đọc được PDF: {type(exc).__name__}") from exc
        try:
            document_outline = extract_document_outline(incoming_path)
        except Exception:
            # Outline is an enhancement; text indexing remains available even
            # when a malformed bookmark tree cannot be read.
            document_outline = {"method": "unavailable", "entries": []}

        _update_job(job_id, stage="Đang chia tài liệu thành đoạn", progress=18)
        chunks = []
        for page in pages:
            for i, text in enumerate(split_into_chunks(page["text"], 900, 150)):
                chunks.append({"id": f"{document_id}_p{page['page_number']:04d}_c{i:03d}",
                               "document_id": document_id, "source": filename,
                               "page_number": page["page_number"], "chunk_index": i,
                               "char_count": len(text), "text": text})
        if not chunks:
            raise ValueError("PDF không trích xuất được văn bản; bản MVP chưa hỗ trợ OCR.")

        batch_size = _embedding_batch_size()
        with MODEL_LOCK:
            collection = get_collection()
            duplicate = reuse_existing(collection)
            if duplicate:
                _finish_job(job_id, result=duplicate)
                return

            _update_job(job_id, stage="Đang nạp mô hình embedding", progress=20)
            embedder = get_embedder()
            total_chunks = len(chunks)
            for start in range(0, total_chunks, batch_size):
                batch = chunks[start:start + batch_size]
                vectors = embedder.encode(
                    ["passage: " + ch["text"] for ch in batch],
                    batch_size=len(batch), normalize_embeddings=True, convert_to_numpy=True,
                )
                if len(vectors.shape) != 2 or vectors.shape[1] != 384:
                    raise RuntimeError("Embedding dimension phải bằng 384.")
                collection.upsert(
                    ids=[ch["id"] for ch in batch], embeddings=vectors.tolist(),
                    documents=[ch["text"] for ch in batch],
                    metadatas=[{k: ch[k] for k in (
                        "document_id", "source", "page_number", "chunk_index", "char_count"
                    )} for ch in batch],
                )
                indexed = True
                progress = 20 + int(70 * min(start + len(batch), total_chunks) / total_chunks)
                _update_job(job_id, stage="Đang tạo embeddings và lưu chỉ mục", progress=progress)

            _update_job(job_id, stage="Đang lưu tài liệu", progress=92)
            stored_name = f"{document_id}_{filename}"
            final_path = RAW_DIR / stored_name
            incoming_path.replace(final_path)
            if SAVE_PROCESSED_JSON:
                name_prefix = f"{Path(filename).stem}_{document_id[:8]}"
                save_json(PROCESSED_DIR / f"{name_prefix}_pages.json", {
                    "document_id": document_id, "source": filename,
                    "page_count": len(pages), "pages": pages,
                })
                save_json(PROCESSED_DIR / f"{name_prefix}_chunks_c900_o150.json", {
                    "document_id": document_id, "source": filename,
                    "chunk_size": 900, "overlap": 150, "total_chunks": len(chunks),
                    "chunks": chunks,
                })
            with db_connect() as con:
                con.execute("INSERT OR REPLACE INTO uploads VALUES (?,?,?)",
                            (document_id, filename, stored_name))
                con.execute(
                    "INSERT OR REPLACE INTO document_outlines (document_id, outline_json, method, created_at) "
                    "VALUES (?,?,?,?)",
                    (document_id, json.dumps(document_outline.get("entries", []), ensure_ascii=False),
                     document_outline.get("method", "unavailable"),
                     datetime.now(timezone.utc).isoformat()),
                )
                con.commit()

        _finish_job(job_id, result={
            "document_id": document_id, "filename": filename,
            "chunk_count": len(chunks), "page_count": len(pages),
            "low_text_pages": [p["page_number"] for p in pages if len(p["text"]) < 30],
            "outline_count": len(document_outline.get("entries", [])),
            "outline_method": document_outline.get("method", "unavailable"),
            "duplicate": False,
        })
    except Exception as exc:
        if indexed and document_id:
            try:
                with MODEL_LOCK:
                    get_collection().delete(where={"document_id": document_id})
            except Exception:
                pass
        if final_path:
            final_path.unlink(missing_ok=True)
        incoming_path.unlink(missing_ok=True)
        _finish_job(job_id, error=str(exc) or type(exc).__name__)


@app.post("/api/documents", status_code=202)
def upload_document(file: UploadFile = File(...)):
    """Accept a PDF quickly; expensive indexing continues in the background."""
    filename = _safe_name(file.filename or "")
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Chỉ hỗ trợ file PDF.")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    job = _new_job(filename)
    incoming_path = RAW_DIR / f".upload_{job.id}.pdf"
    total = 0
    try:
        with incoming_path.open("wb") as stream:
            while True:
                part = file.file.read(1024 * 1024)
                if not part:
                    break
                total += len(part)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "PDF vượt giới hạn 40 MB.")
                stream.write(part)
        if total < 5 or incoming_path.open("rb").read(5) != b"%PDF-":
            raise HTTPException(400, "File không có chữ ký PDF hợp lệ.")
    except Exception:
        incoming_path.unlink(missing_ok=True)
        with JOB_LOCK:
            JOBS.pop(job.id, None)
        raise
    finally:
        file.file.close()
    INDEX_EXECUTOR.submit(_index_document, job.id, incoming_path, filename)
    return _job_payload(job)


@app.get("/api/jobs/{job_id}")
def index_job(job_id: str):
    with JOB_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(404, "Không tìm thấy tác vụ lập chỉ mục.")
        return _job_payload(job)


@app.get("/api/documents/{document_id}/file")
def view_document(document_id: str):
    with MODEL_LOCK:
        data = _doc_chunks(get_collection(), document_id)
        if not data["ids"]:
            raise HTTPException(404, "Không tìm thấy tài liệu.")
        source_name = (data["metadatas"][0] or {}).get("source")
        path = _doc_file(document_id, source_name)
        if not path:
            raise HTTPException(404, "Chỉ có vector index; chưa có file PDF gốc trên máy.")
        return FileResponse(path, media_type="application/pdf", filename=source_name,
                            content_disposition_type="inline")


@app.get("/api/documents/{document_id}/outline")
def document_outline(document_id: str):
    with MODEL_LOCK:
        data = _doc_chunks(get_collection(), document_id)
        if not data["ids"]:
            raise HTTPException(404, "Không tìm thấy tài liệu.")
        filename = (data["metadatas"][0] or {}).get("source")
        outline = _ensure_document_outline(document_id, filename)
    return {"document_id": document_id, **outline}


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: str):
    with MODEL_LOCK:
        collection = get_collection()
        data = _doc_chunks(collection, document_id)
        if not data["ids"]:
            raise HTTPException(404, "Không tìm thấy tài liệu.")
        filename = (data["metadatas"][0] or {}).get("source", "")
        collection.delete(where={"document_id": document_id})
        # Only delete files explicitly uploaded through the web app.
        with db_connect() as con:
            row = con.execute("SELECT stored_name FROM uploads WHERE document_id=?", (document_id,)).fetchone()
            con.execute("DELETE FROM uploads WHERE document_id=?", (document_id,))
            con.execute("DELETE FROM messages WHERE document_id=?", (document_id,))
            con.execute("DELETE FROM document_outlines WHERE document_id=?", (document_id,))
            con.execute("DELETE FROM section_summaries WHERE document_id=?", (document_id,))
            con.commit()
        if row:
            path = RAW_DIR / row["stored_name"]
            if path.resolve().is_relative_to(RAW_DIR.resolve()):
                path.unlink(missing_ok=True)
        for path in PROCESSED_DIR.glob(f"*_{document_id[:8]}_*.json"):
            path.unlink(missing_ok=True)
        for path in PROCESSED_DIR.glob(f"*_{document_id[:8]}_pages.json"):
            path.unlink(missing_ok=True)
        return {"ok": True, "document_id": document_id, "filename": filename}


@app.get("/api/history/{document_id}")
def history(document_id: str):
    with db_connect() as con:
        rows = con.execute(
            "SELECT * FROM messages WHERE document_id=? ORDER BY created_at, id LIMIT 500",
            (document_id,),
        ).fetchall()
    return {"messages": [{"id": r["id"], "question": r["question"],
                          "answer": r["answer"], "sources": json.loads(r["sources"]),
                          "created_at": r["created_at"]} for r in rows]}


@app.delete("/api/history/{document_id}")
def clear_history(document_id: str):
    with db_connect() as con:
        con.execute("DELETE FROM messages WHERE document_id=?", (document_id,))
        con.commit()
    return {"ok": True}


@app.post("/api/chat")
def chat(req: ChatRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(400, "Câu hỏi không được để trống.")
    route = route_query(question, req.mode)
    task = route_document_task(question) if route != "ai_knowledge" else "rag"
    if route in {"document_only", "hybrid_learning"} and not req.document_id:
        raise HTTPException(400, "Hãy chọn tài liệu trước khi dùng chế độ dựa trên tài liệu.")

    with MODEL_LOCK:
        if task == "document_outline":
            collection = get_collection()
            items = _doc_chunks(collection, req.document_id)
            if not items["ids"]:
                raise HTTPException(404, "Chưa có tài liệu đã lập chỉ mục với document_id này.")
            filename = (items["metadatas"][0] or {}).get("source")
            outline = _ensure_document_outline(req.document_id, filename)
            answer = format_document_outline(outline, outline_scope(question))
            result = {
                "id": uuid4().hex,
                "document_id": req.document_id,
                "question": question,
                "answer": answer,
                "route": route,
                "task": task,
                "refusal": not bool(outline.get("entries")),
                "sources": [],
                "outline": outline.get("entries", []),
                "outline_method": outline.get("method", "unavailable"),
                "retrieved_chunks": [],
                "retrieval_config": {"top_k": 0, "candidate_k": 0,
                                     "lexical_weight": req.lexical_weight, "context_chars": 0},
                "citation_validation": {"valid_source_refs": [], "invalid_source_refs": [],
                                        "semantic_status": "not_applicable",
                                        "note": "Cấu trúc được đọc trực tiếp từ metadata PDF, không qua RAG."},
                "warnings": [],
                "retrieval_seconds": 0.0,
                "generation_seconds": 0.0,
                "output_tokens": 0,
                "temperature": CHAT_TEMPERATURE,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            _store_chat_result(result)
            return result

        if task == "hierarchical_summary":
            collection = get_collection()
            items = _doc_chunks(collection, req.document_id)
            if not items["ids"]:
                raise HTTPException(404, "Chưa có tài liệu đã lập chỉ mục với document_id này.")
            from hybrid_search import Chunk
            chunks = [Chunk(chunk_id, text or "", meta or {}) for chunk_id, text, meta in zip(
                items["ids"], items["documents"], items["metadatas"]
            ) if (text or "").strip()]
            if not chunks:
                raise HTTPException(422, "Tài liệu không có đoạn văn bản để tạo tóm tắt.")
            filename = (items["metadatas"][0] or {}).get("source", "?")
            page_count = max(
                (int((chunk.meta or {}).get("page_number", 0)) for chunk in chunks), default=0
            )
            outline = _ensure_document_outline(req.document_id, filename)
            started = perf_counter()
            summaries = _ensure_section_summaries(req.document_id, chunks, outline, page_count)
            context, sources = _hierarchical_context(summaries, filename)
            if not sources:
                raise HTTPException(422, "Không tạo được các phần tóm tắt cho tài liệu này.")
            try:
                reply = get_ollama().chat(
                    model=OLLAMA_MODEL,
                    messages=[{"role": "system", "content": HIERARCHICAL_SUMMARY_SYSTEM_PROMPT},
                              {"role": "user", "content": build_hierarchical_summary_prompt(question, context)}],
                    options={"num_ctx": 4096, "num_predict": HIERARCHICAL_SUMMARY_NUM_PREDICT,
                             "temperature": CHAT_TEMPERATURE},
                )
            except Exception as exc:
                raise HTTPException(503, "Không kết nối được Ollama khi tổng hợp tài liệu.") from exc
            generation_seconds = perf_counter() - started
            raw_answer = (reply.message.content or "").strip()
            normalized_answer, valid, invalid, removed_ungrounded_tail = sanitize_document_answer(raw_answer, sources)
            is_refusal = REFUSAL in normalized_answer
            public_sources = [{
                "ref": source["ref"], "filename": source["source"], "page": source["page_number"],
                "chunk_id": source["chunk_id"],
                "excerpt": f"{source['section_title']} — tóm tắt phần.",
                "context_excerpt": (
                    f"{source['section_title']} (trang {source['page_number']}–{source['section_end_page']}):\n"
                    f"{source['text']}"
                ),
                "truncated": source["truncated"], "cited": source["ref"] in valid and not is_refusal,
                "kind": "chapter_summary",
            } for source in sources]
            warnings = []
            if removed_ungrounded_tail:
                warnings.append("Đã lược bỏ phần tóm tắt dài hoặc không có căn cứ rõ ràng.")
            elif invalid:
                warnings.append("Model dẫn số nguồn không tồn tại trong các tóm tắt chương; ký hiệu đó đã được ẩn.")
            if not valid and not is_refusal:
                warnings.append("Bản tổng hợp chưa chứa trích dẫn chương hợp lệ.")
            result = {
                "id": uuid4().hex,
                "document_id": req.document_id,
                "question": question,
                "answer": normalized_answer,
                "route": route,
                "task": task,
                "refusal": is_refusal,
                "sources": public_sources,
                "outline_method": outline.get("method", "unavailable"),
                "hierarchy": {"section_count": len(summaries),
                              "cached_section_count": sum(bool(section.get("cached")) for section in summaries)},
                "retrieved_chunks": [],
                "retrieval_config": {"top_k": 0, "candidate_k": 0,
                                     "lexical_weight": req.lexical_weight,
                                     "context_chars": sum(source["chars"] for source in sources)},
                "citation_validation": {
                    "valid_source_refs": valid, "invalid_source_refs": invalid,
                    "semantic_status": "manual_review_required",
                    "note": "Nguồn là tóm tắt chương đã cache; mở trang PDF tương ứng để đối chiếu.",
                },
                "warnings": warnings,
                "retrieval_seconds": 0.0,
                "generation_seconds": round(generation_seconds, 3),
                "output_tokens": reply.eval_count or 0,
                "temperature": CHAT_TEMPERATURE,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            _store_chat_result(result)
            return result

        sources = []
        retrieved_chunks = []
        retrieval_seconds = 0.0
        if route != "ai_knowledge":
            collection = get_collection()
            items = _doc_chunks(collection, req.document_id)
            from hybrid_search import Chunk
            chunks = [Chunk(i, t or "", m or {}) for i,t,m in zip(
                items["ids"], items["documents"], items["metadatas"]
            ) if (t or "").strip()]
            if not chunks:
                raise HTTPException(404, "Chưa có tài liệu đã lập chỉ mục với document_id này.")
            id_map = {chunk.id: chunk for chunk in chunks}
            started = perf_counter()
            retrieval = retrieve(collection, chunks, {"document_id": req.document_id},
                                 question, get_embedder(), lexical_weight=req.lexical_weight,
                                 candidate_k=min(CHAT_CANDIDATE_K, len(chunks)))
            ranking = retrieval["hybrid"]
            retrieval_seconds = perf_counter() - started
            context, sources = build_context(ranking, id_map, CHAT_TOP_K,
                                             CHAT_CHARS_PER_CHUNK, CHAT_CONTEXT_CHARS)
            if not sources:
                raise HTTPException(422, "Không tìm được đoạn tài liệu có văn bản.")
            sent_chunk_ids = {source["chunk_id"] for source in sources}
            retrieved_chunks = [{**item, "sent_to_llm": item["chunk_id"] in sent_chunk_ids}
                                for item in getattr(retrieval, "diagnostics", {}).get("hybrid", [])]
            system_prompt = SYSTEM_PROMPT if route == "document_only" else HYBRID_SYSTEM_PROMPT
            user_prompt = (build_user_prompt(question, context) if route == "document_only"
                           else build_hybrid_user_prompt(question, context))
        else:
            system_prompt = KNOWLEDGE_SYSTEM_PROMPT
            user_prompt = build_knowledge_prompt(question)

        started = perf_counter()
        try:
            reply = get_ollama().chat(
                model=OLLAMA_MODEL,
                messages=[{"role": "system", "content": system_prompt},
                          {"role": "user", "content": user_prompt}],
                options={"num_ctx": 4096, "num_predict": answer_token_limit(question),
                         "temperature": CHAT_TEMPERATURE},
            )
        except Exception as exc:
            raise HTTPException(503, "Không kết nối được Ollama. Kiểm tra 'ollama list' và model qwen2.5:3b.") from exc
        generation_seconds = perf_counter() - started
        answer = (reply.message.content or "").strip()
        allowed = {s["ref"] for s in sources}
        removed_ungrounded_tail = False
        if route == "document_only":
            normalized_answer, valid, invalid, removed_ungrounded_tail = sanitize_document_answer(answer, sources)
        elif route == "hybrid_learning":
            valid, invalid = cited_source_numbers(answer, sources)
            # Keep the explicitly allowed AI-additional section, but never render
            # fabricated PDF citation IDs as if they were meaningful evidence.
            normalized_answer = CITATION_PATTERN.sub(
                lambda match: f"[{int(match.group(1))}]" if int(match.group(1)) in allowed else "",
                answer,
            )
        else:
            normalized_answer, valid, invalid = answer, [], []
        if not normalized_answer:
            normalized_answer = "(Mô hình không tạo câu trả lời.)"
        is_refusal = route != "ai_knowledge" and REFUSAL in normalized_answer
        public_sources = [{
            "ref": s["ref"], "filename": s["source"], "page": s["page_number"],
            "chunk_id": s["chunk_id"], "excerpt": s["text"][:480],
            # This is the exact (possibly truncated) evidence that was sent to
            # Qwen, so a user can inspect whether a citation supports a claim.
            "context_excerpt": s["text"], "truncated": s["truncated"],
            "cited": s["ref"] in valid and not is_refusal,
        } for s in sources]
        warnings = []
        if removed_ungrounded_tail:
            warnings.append("Đã lược bỏ phần trả lời dài hoặc không có căn cứ rõ ràng.")
        elif invalid and route != "ai_knowledge":
            warnings.append("Model dẫn số nguồn không tồn tại trong ngữ cảnh; ký hiệu đó đã được ẩn.")
        if route != "ai_knowledge" and not valid and not is_refusal:
            warnings.append("Câu trả lời chưa chứa trích dẫn hợp lệ.")
        result = {
            "id": uuid4().hex,
            "document_id": req.document_id,
            "question": question,
            "answer": normalized_answer,
            "route": route,
            "task": task,
            "refusal": is_refusal,
            "sources": public_sources,
            "retrieved_chunks": retrieved_chunks,
            "retrieval_config": {
                "top_k": CHAT_TOP_K if route != "ai_knowledge" else 0,
                "candidate_k": min(CHAT_CANDIDATE_K, len(chunks)) if route != "ai_knowledge" else 0,
                "lexical_weight": req.lexical_weight,
                "context_chars": sum(source["chars"] for source in sources),
            },
            "citation_validation": {
                "valid_source_refs": valid,
                "invalid_source_refs": invalid,
                "semantic_status": "manual_review_required",
                "note": "ID nguồn đã được kiểm tra; đối chiếu context_excerpt để xác minh từng phát biểu.",
            },
            "warnings": warnings,
            "retrieval_seconds": round(retrieval_seconds, 3),
            "generation_seconds": round(generation_seconds, 3),
            "output_tokens": reply.eval_count or 0,
            "temperature": CHAT_TEMPERATURE,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        _store_chat_result(result)
        return result
