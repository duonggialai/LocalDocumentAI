r"""Giai doan 3: tao embeddings E5 va luu vao ChromaDB local.

Vi du (tu thu muc backend):
    python build_index.py --input ..\data\processed\Sample_e43d9bac_chunks_c900_o150.json

Neu data/processed chi co 1 file *_chunks_*.json, co the chay:
    python build_index.py
"""

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_DB = PROJECT_ROOT / "data" / "chroma_e5_small"
MODEL_NAME = "intfloat/multilingual-e5-small"
COLLECTION_NAME = "document_chunks"


def choose_input_file(value: Path | None) -> Path:
    if value is not None:
        path = value.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Khong tim thay JSON: {path}")
        return path

    matches = sorted(PROCESSED_DIR.glob("*_chunks_*.json"))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(f"Khong co file chunks JSON trong {PROCESSED_DIR}")
    names = "\n".join(f"  - {p.name}" for p in matches)
    raise ValueError(
        "Tim thay nhieu file chunks JSON. Hay chon bang --input:\n" + names
    )


def read_chunks(path: Path) -> tuple[str, list[dict]]:
    with path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)

    document_id = data.get("document_id")
    raw_chunks = data.get("chunks")
    if not isinstance(document_id, str) or not document_id:
        raise ValueError("Thieu document_id trong JSON")
    if not isinstance(raw_chunks, list) or not raw_chunks:
        raise ValueError("JSON khong co danh sach chunks")

    chunks = []
    for chunk in raw_chunks:
        content = str(chunk.get("text", "")).strip()
        if not content:
            continue
        if not chunk.get("id") or not chunk.get("source"):
            raise ValueError("Chunk thieu id hoac source")
        chunks.append(chunk)

    if not chunks:
        raise ValueError("Khong co chunk nao co van ban de danh index")
    if len({c["id"] for c in chunks}) != len(chunks):
        raise ValueError("Co chunk ID trung nhau")
    return document_id, chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Index chunks JSON vao ChromaDB")
    parser.add_argument("--input", type=Path, help="Duong dan file *_chunks_*.json")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="Thu muc Chroma local")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size phai >= 1")

    input_path = choose_input_file(args.input)
    document_id, chunks = read_chunks(input_path)

    # Import sau khi validate JSON de thong bao loi nhanh va ro rang.
    import chromadb
    from chromadb.config import Settings
    from sentence_transformers import SentenceTransformer

    print(f"Input: {input_path}")
    print(f"Document ID: {document_id}")
    print(f"So chunks hop le: {len(chunks)}")
    print(f"Dang nap embedding model {MODEL_NAME} (CPU)...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    # E5 bat buoc tien to passage: cho cac doan van ban.
    inputs = ["passage: " + chunk["text"].strip() for chunk in chunks]
    vectors = model.encode(
        inputs,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    if len(vectors.shape) != 2 or vectors.shape[1] != 384:
        raise RuntimeError(f"Kich thuoc embeddings khong dung: {vectors.shape}")

    db_dir = args.db.resolve()
    db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(db_dir), settings=Settings(anonymized_telemetry=False)
    )
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"embedding_model": MODEL_NAME}
    )
    saved_model = (collection.metadata or {}).get("embedding_model")
    if saved_model and saved_model != MODEL_NAME:
        raise RuntimeError(f"Collection dang dung embedding model: {saved_model}")

    # Khi index lai cung mot PDF (vi du doi chunk_size), xoa chunks cu
    # cua rieng PDF do truoc khi them lai, tranh duplicate va du lieu cu.
    if collection.count() > 0:
        collection.delete(where={"document_id": document_id})

    for start in range(0, len(chunks), 64):
        subset = chunks[start : start + 64]
        subset_vectors = vectors[start : start + 64].tolist()
        collection.upsert(
            ids=[chunk["id"] for chunk in subset],
            embeddings=subset_vectors,
            documents=[chunk["text"] for chunk in subset],
            metadatas=[
                {
                    "document_id": document_id,
                    "source": chunk["source"],
                    "page_number": int(chunk["page_number"]),
                    "chunk_index": int(chunk["chunk_index"]),
                    "char_count": int(chunk["char_count"]),
                }
                for chunk in subset
            ],
        )

    print("\n=== INDEX THANH CONG ===")
    print(f"Vector dimension: {vectors.shape[1]}")
    print(f"So chunks cua PDF: {len(chunks)}")
    print(f"Tong vectors trong collection: {collection.count()}")
    print(f"Chroma DB: {db_dir}")
    print(f"Collection: {COLLECTION_NAME}")


if __name__ == "__main__":
    main()
