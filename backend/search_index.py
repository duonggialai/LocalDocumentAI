"""Giai doan 3: semantic search tren ChromaDB da duoc tao boi build_index.py.

Vi du:
    python search_index.py --query "Ung dung xu ly anh so trong y te?" --top-k 5
    python search_index.py    # Nhap cau hoi tu ban phim
"""

import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = PROJECT_ROOT / "data" / "chroma_e5_small"
MODEL_NAME = "intfloat/multilingual-e5-small"
COLLECTION_NAME = "document_chunks"


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic search voi multilingual-E5")
    parser.add_argument("--query", type=str, help="Cau hoi tieng Viet")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--document-id", type=str, help="Tuy chon: chi tim trong 1 PDF")
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k phai >= 1")
    question = (args.query or input("Nhap cau hoi: ")).strip()
    if not question:
        parser.error("Cau hoi khong duoc rong")
    db_path = args.db.resolve()
    if not db_path.exists():
        parser.error(f"Chua co ChromaDB tai {db_path}. Hay chay build_index.py truoc")

    import chromadb
    from chromadb.config import Settings
    from sentence_transformers import SentenceTransformer

    client = chromadb.PersistentClient(
        path=str(db_path), settings=Settings(anonymized_telemetry=False)
    )
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
    except Exception as exc:
        raise RuntimeError("Khong tim thay collection. Hay chay build_index.py truoc") from exc

    total = collection.count()
    if total == 0:
        raise RuntimeError("Collection rong. Hay chay build_index.py truoc")
    saved_model = (collection.metadata or {}).get("embedding_model")
    if saved_model and saved_model != MODEL_NAME:
        raise RuntimeError(f"Collection dang dung model khac: {saved_model}")

    print(f"Dang tai embedding model {MODEL_NAME} (CPU)...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    # E5 bat buoc tien to query: cho cau hoi.
    query_vec = model.encode(
        ["query: " + question], normalize_embeddings=True, convert_to_numpy=True
    ).tolist()

    result = collection.query(
        query_embeddings=query_vec,
        n_results=min(args.top_k, total),
        where={"document_id": args.document_id} if args.document_id else None,
        include=["documents", "metadatas", "distances"],
    )

    ids = result["ids"][0]
    documents = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]

    print(f"\n=== TOP {len(ids)} KET QUA ===")
    print(f"Cau hoi: {question}")
    print("Distance (L2) cang thap thi vector cang gan; khong phai do tin cay.")
    if not ids:
        print("Khong co ket qua phu hop voi bo loc tai lieu.")
        return

    for rank, (chunk_id, doc, meta, distance) in enumerate(
        zip(ids, documents, metadatas, distances), start=1
    ):
        meta = meta or {}
        print(f"\n[{rank}] {meta.get('source', '?')} | trang {meta.get('page_number', '?')}")
        print(f"Chunk ID: {chunk_id}")
        print(f"Distance L2: {float(distance):.4f}")
        print(f"Noi dung: {doc}")


if __name__ == "__main__":
    main()
