#!/usr/bin/env python3
"""Local Document AI — Retrieval v2: dense E5 + BM25 + weighted RRF.

Run inside backend, using your existing data/chroma_e5_small index:
    python hybrid_search.py --query "Xử lý ảnh số ứng dụng trong y tế như thế nào?" --compare-page 18
    python hybrid_search.py --query "Ứng dụng của MRI?" --mode hybrid --top-k 5

No re-indexing or external LLM required. Run with --help for parameters.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import re
import unicodedata

MODEL_NAME = "intfloat/multilingual-e5-small"
COLLECTION_NAME = "document_chunks"
DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "chroma_e5_small"

# Conservative Vietnamese function-word list. Keep topic-bearing terms like 'ung',
# 'dung', 'anh', 'so', 'y', 'te' so original query/document overlap is preserved.
STOPWORDS = frozenset({
    "là", "của", "các", "một", "những", "và", "trong", "cho", "theo",
    "như", "thế", "nào", "được", "có", "đến", "với", "từ", "về", "ở",
    "này", "đó", "khi", "hay", "thì", "để", "gì", "bao", "nhiêu", "ra",
    "trên", "dưới", "bằng", "lại", "rằng", "mà", "làm"
})


@dataclass
class Chunk:
    id: str
    text: str
    meta: dict


class RetrievalResult(dict):
    """Backward-compatible rankings with inspectable scoring details.

    Existing callers still use result["hybrid"] / .items().  The extra
    diagnostics attribute deliberately stays outside the mapping so evaluation
    loops do not mistake it for another retrieval mode.
    """
    def __init__(self, rankings: dict[str, list[str]], diagnostics: dict[str, list[dict]]):
        super().__init__(rankings)
        self.diagnostics = diagnostics


def tokens(text: str) -> list[str]:
    """Unicode-aware Vietnamese syllables + adjacent syllable bigrams.

    Vietnamese is commonly written with spaces inside multi-syllable words
    (e.g. 'y tế'). The bigrams help preserve those local phrases without a
    heavyweight tokenizer dependency.
    """
    normalized = unicodedata.normalize("NFC", text).casefold()
    syllables = [t for t in re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)
                 if t not in STOPWORDS and not t.isdigit()]
    return syllables + [f"{a}_{b}" for a, b in zip(syllables, syllables[1:])]


def title_hint(text: str, page_total: int) -> str:
    """Heuristic for lecture slides with a header like '18 of Ví dụ: Y tế34'.

    Fall back to a short opening span for other PDFs; never change stored text.
    """
    s = text.strip()
    m = re.match(r"^\d{1,4}\s+of\s+", s, flags=re.I)
    if m:
        header = s[m.end():]
        # Many exported slide decks put the total number of pages directly
        # beside the title. Guard to only inspect the first 100 chars.
        marker = re.search(rf"(?<!\d){page_total}(?!\d)", header[:100])
        if marker and marker.start() > 0:
            return header[:marker.start()].strip(" -:;,. ")[:110]
        return header[:70]
    return s[:70]


def bm25_scores(chunks: list[Chunk], question: str) -> list[float]:
    """Small-corpus Okapi BM25, with additional weight on leading title words.

    Uses positive Lucene-style smoothed IDF. Fine for a few hundred chunks;
    for a large library replace this with an inverted index or SQLite FTS.
    """
    n = len(chunks)
    if n == 0:
        return []
    page_total = max((int(c.meta.get("page_number", 0)) for c in chunks), default=0)
    corpus = []
    for chunk in chunks:
        body = tokens(chunk.text)
        title = tokens(title_hint(chunk.text, page_total))
        corpus.append(body + 2 * title)  # title boost, not page-specific

    df = Counter()
    for doc in corpus:
        df.update(set(doc))
    lengths = [len(doc) for doc in corpus]
    avgdl = max(sum(lengths) / n, 1.0)
    qterms = set(tokens(question))
    k1, b = 1.5, 0.75
    scores = []
    for doc, dl in zip(corpus, lengths):
        tf = Counter(doc)
        score = 0.0
        for term in qterms:
            if term not in tf:
                continue
            idf = math.log(1.0 + (n - df[term] + 0.5) / (df[term] + 0.5))
            freq = tf[term]
            score += idf * (freq * (k1 + 1.0)) / (
                freq + k1 * (1.0 - b + b * dl / avgdl)
            )
        scores.append(score)
    return scores


def weighted_rrf(dense_ids: list[str], lexical_ids: list[str],
                 lexical_weight: float = 0.65, k: int = 60) -> list[str]:
    """Fuse ranking positions, not incomparable distance/BM25 score scales."""
    scores = weighted_rrf_scores(dense_ids, lexical_ids, lexical_weight, k)
    dense_positions = {x: i for i, x in enumerate(dense_ids)}
    return sorted(scores, key=lambda x: (-scores[x], dense_positions.get(x, 10**9), x))


def weighted_rrf_scores(dense_ids: list[str], lexical_ids: list[str],
                        lexical_weight: float = 0.65, k: int = 60) -> dict[str, float]:
    """Return explainable weighted-RRF scores for a pair of rankings."""
    scores: dict[str, float] = {}
    for rank, chunk_id in enumerate(dense_ids, 1):
        scores[chunk_id] = scores.get(chunk_id, 0) + (1 - lexical_weight) / (k + rank)
    for rank, chunk_id in enumerate(lexical_ids, 1):
        scores[chunk_id] = scores.get(chunk_id, 0) + lexical_weight / (k + rank)
    return scores


def load_engine(db_path: Path, document_id: str | None = None):
    import chromadb
    from chromadb.config import Settings

    if not db_path.exists():
        raise FileNotFoundError(f"Khong co ChromaDB: {db_path}")
    client = chromadb.PersistentClient(
        path=str(db_path.resolve()), settings=Settings(anonymized_telemetry=False)
    )
    collection = client.get_collection(name=COLLECTION_NAME)
    model_in_db = (collection.metadata or {}).get("embedding_model")
    if model_in_db and model_in_db != MODEL_NAME:
        raise ValueError(f"Embedding model khong khop: {model_in_db}")

    where = {"document_id": document_id} if document_id else None
    items = collection.get(where=where, include=["documents", "metadatas"])
    records = [Chunk(i, t or "", m or {}) for i, t, m in zip(
        items["ids"], items["documents"], items["metadatas"]
    ) if (t or "").strip()]
    if not records:
        raise ValueError("Khong co chunks trong collection / document ID da chon")
    return collection, records, where


def retrieve(collection, chunks: list[Chunk], where: dict | None,
             question: str, model, lexical_weight: float = 0.65,
             rrf_k: int = 60, candidate_k: int = 150) -> dict[str, list[str]]:
    query_vec = model.encode(
        ["query: " + question], normalize_embeddings=True, convert_to_numpy=True
    ).tolist()
    result = collection.query(
        query_embeddings=query_vec,
        n_results=min(len(chunks), candidate_k),
        where=where,
        include=["distances"],
    )
    dense = result["ids"][0]
    dense_distances = result.get("distances", [[]])[0] or []
    dense_distance_by_id = dict(zip(dense, dense_distances))
    lex_scores = bm25_scores(chunks, question)
    scored_lexical = [(chunk, score) for chunk, score in sorted(
        zip(chunks, lex_scores), key=lambda v: (-v[1], v[0].id)
    ) if score > 0]
    lexical = [chunk.id for chunk, _ in scored_lexical[:candidate_k]]
    hybrid = weighted_rrf(dense, lexical, lexical_weight, rrf_k)
    hybrid_scores = weighted_rrf_scores(dense, lexical, lexical_weight, rrf_k)
    dense_rank = {chunk_id: rank for rank, chunk_id in enumerate(dense, 1)}
    lexical_rank = {chunk_id: rank for rank, chunk_id in enumerate(lexical, 1)}
    bm25_score = {chunk.id: score for chunk, score in scored_lexical}
    chunks_by_id = {chunk.id: chunk for chunk in chunks}
    diagnostics = []
    for rank, chunk_id in enumerate(hybrid, 1):
        chunk = chunks_by_id[chunk_id]
        distance = dense_distance_by_id.get(chunk_id)
        diagnostics.append({
            "rank": rank,
            "chunk_id": chunk_id,
            "filename": chunk.meta.get("source", "?"),
            "page": chunk.meta.get("page_number"),
            # Chroma's configured metric can vary. Keep raw distance (lower is
            # better) instead of falsely labelling it as a universal cosine score.
            "dense_distance": round(float(distance), 5) if distance is not None else None,
            "bm25_score": round(float(bm25_score.get(chunk_id, 0.0)), 5),
            "hybrid_score": round(float(hybrid_scores[chunk_id]), 7),
            "dense_rank": dense_rank.get(chunk_id),
            "bm25_rank": lexical_rank.get(chunk_id),
            "excerpt": chunk.text[:480],
        })
    return RetrievalResult({"dense": dense, "bm25": lexical, "hybrid": hybrid}, {"hybrid": diagnostics})


def rank_of_page(ranking: list[str], id_to_chunk: dict[str, Chunk],
                 page_number: int) -> int | None:
    for rank, id_ in enumerate(ranking, 1):
        if id_to_chunk[id_].meta.get("page_number") == page_number:
            return rank
    return None


def display(ranked: list[str], id_to_chunk: dict[str, Chunk], label: str,
            top_k: int, question: str) -> None:
    print(f"\n=== {label.upper()} | TOP {min(top_k, len(ranked))} ===")
    print(f"Cau hoi: {question}")
    if not ranked:
        print("Khong co ket qua")
        return
    for i, chunk_id in enumerate(ranked[:top_k], 1):
        c = id_to_chunk[chunk_id]
        print(f"\n[{i}] {c.meta.get('source', '?')} | Trang {c.meta.get('page_number', '?')}")
        print(f"    ID: {chunk_id}")
        print(f"    {c.text[:420]}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Retrieval v2: E5 dense + BM25 + hybrid RRF")
    ap.add_argument("--query", help="Cau hoi tieng Viet")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--document-id", help="Chi tim trong PDF nay")
    ap.add_argument("--mode", choices=["dense", "bm25", "hybrid", "all"], default="all")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--compare-page", type=int, help="So sanh hang cua trang PDF nay")
    ap.add_argument("--lexical-weight", type=float, default=0.65,
                    help="Trong so BM25 trong RRF (mac dinh 0.65)")
    ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument("--candidate-k", type=int, default=150)
    args = ap.parse_args()
    if not (0 <= args.lexical_weight <= 1):
        ap.error("--lexical-weight phai trong [0,1]")
    if args.top_k < 1 or args.candidate_k < 1 or args.rrf_k < 1:
        ap.error("top-k, candidate-k va rrf-k phai >= 1")
    question = (args.query or input("Nhap cau hoi: ")).strip()
    if not question:
        ap.error("Cau hoi rong")

    collection, chunks, where = load_engine(args.db, args.document_id)
    print(f"Da doc {len(chunks)} chunks tu ChromaDB; khong can index lai.")
    from sentence_transformers import SentenceTransformer
    print("Nap E5-small tren CPU...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    rankings = retrieve(
        collection, chunks, where, question, model,
        args.lexical_weight, args.rrf_k, args.candidate_k,
    )
    by_id = {c.id: c for c in chunks}
    if args.compare_page is not None:
        print(f"\n=== THU HANG TRANG {args.compare_page} ===")
        for mode, ids in rankings.items():
            rank = rank_of_page(ids, by_id, args.compare_page)
            print(f"{mode:7}: {rank if rank else 'Khong xuat hien trong tap ung vien'}")
    modes = rankings.keys() if args.mode == "all" else [args.mode]
    for mode in modes:
        display(rankings[mode], by_id, mode, args.top_k, question)
    print("\nLuu y: Thu hang khong phai do tin cay hay do chinh xac tu dong.")


if __name__ == "__main__":
    main()
