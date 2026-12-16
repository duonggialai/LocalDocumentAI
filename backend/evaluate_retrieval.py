#!/usr/bin/env python3
"""Compare dense/BM25/hybrid Hit@K on a small manually-labelled page set.

Example:
  python evaluate_retrieval.py --tests retrieval_tests.json
"""
import argparse
import json
from pathlib import Path
from hybrid_search import DEFAULT_DB, MODEL_NAME, load_engine, retrieve


def main():
    p = argparse.ArgumentParser(description="Danh gia do chinh xac truy xuat theo trang")
    p.add_argument("--tests", type=Path, default=Path(__file__).with_name("retrieval_tests.json"))
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--document-id")
    p.add_argument("--lexical-weight", type=float, default=0.65)
    p.add_argument("--top-k", type=int, default=5)
    args = p.parse_args()
    tests = json.loads(args.tests.read_text(encoding="utf-8"))
    if not isinstance(tests, list) or not tests:
        raise ValueError("tests.json phai la danh sach cau hoi")
    collection, chunks, where = load_engine(args.db, args.document_id)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    by_id = {c.id: c for c in chunks}
    hits = {name: {1: 0, 3: 0, 5: 0} for name in ("dense", "bm25", "hybrid")}

    for test in tests:
        q = test["query"]
        pages = set(test["relevant_pages"])
        rankings = retrieve(collection, chunks, where, q, model, args.lexical_weight)
        print(f"\nCau hoi: {q} | Trang dung: {sorted(pages)}")
        for mode, ranking in rankings.items():
            actual_pages = [by_id[cid].meta.get("page_number") for cid in ranking]
            for k in (1, 3, 5):
                if any(page in pages for page in actual_pages[:k]):
                    hits[mode][k] += 1
            first = next((i for i, page in enumerate(actual_pages, 1) if page in pages), None)
            print(f"  {mode:7}: trang top-5 {actual_pages[:5]} | first-hit rank {first or '-'}")

    print(f"\n=== HIT@K (N={len(tests)}) ===")
    for mode, records in hits.items():
        print(f"{mode:7}: " + ", ".join(
            f"Hit@{k}={count}/{len(tests)} ({count/len(tests):.1%})"
            for k, count in records.items()
        ))
    print("Luu y: Day la Hit@K tren nhan trang thu cong, khong phai answer accuracy.")


if __name__ == "__main__":
    main()
