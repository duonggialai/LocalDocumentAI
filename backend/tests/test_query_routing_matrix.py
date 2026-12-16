"""One-thousand fast regression cases for query-task routing and citation safety.

These deliberately exercise wording variants rather than model quality.  They
run without Chroma, E5 or Ollama, so every commit can check the routing rules.
"""

import pytest

import api
import rag_chat


# 250 queries that must use the whole-document outline, not Top-K RAG.
STRUCTURE_CASES = [
    f"{prefix} {phrase} {suffix}".strip()
    for index in range(250)
    for prefix, phrase, suffix in [(
        ("Tài liệu này", "PDF này", "Bài viết này", "Văn bản này")[index % 4],
        (
            "có những chương chính nào",
            "mục lục gồm những phần nào",
            "có bao nhiêu chương",
            "danh sách chương là gì",
            "cấu trúc tài liệu ra sao",
        )[index % 5],
        ("?", "", " — hãy liệt kê đầy đủ", " giúp mình nhé")[index % 4],
    )]
]

# 250 queries containing similar words that are *not* requests for a PDF TOC.
NON_STRUCTURE_CASES = [
    (
        f"Giải thích các phần tử thứ {index} trong vector và cách chúng hoạt động."
        if index % 2 == 0
        else f"Cấu trúc dữ liệu số {index} được dùng trong thuật toán nào?"
    )
    for index in range(250)
]

# 250 requests where the explicit user instruction to avoid a document wins,
# even though the sentence contains the word 'tài liệu'.
AI_KNOWLEDGE_CASES = [
    f"Không cần tài liệu, thay vì tài liệu nói gì hãy giải thích kiến thức chung số {index}."
    for index in range(250)
]

# 250 citation variants: each has one allowed source then a fabricated source.
CITATION_CASES = [
    ((index % 8) + 1, f"Ý có bằng chứng [{(index % 8) + 1}]. Ý ngoài ngữ cảnh [{(index % 8) + 2}].")
    for index in range(250)
]


@pytest.mark.parametrize("question", STRUCTURE_CASES)
def test_structure_questions_never_use_top_k_rag(question):
    assert api.route_document_task(question) == "document_outline"


@pytest.mark.parametrize("question", NON_STRUCTURE_CASES)
def test_similar_words_do_not_accidentally_route_to_outline(question):
    assert api.route_document_task(question) == "rag"


@pytest.mark.parametrize("question", AI_KNOWLEDGE_CASES)
def test_explicit_no_document_instruction_has_priority(question):
    assert api.route_query(question, "auto") == "ai_knowledge"


@pytest.mark.parametrize("allowed_ref, answer", CITATION_CASES)
def test_fabricated_citation_tail_is_never_rendered(allowed_ref, answer):
    sources = [{"ref": ref} for ref in range(1, allowed_ref + 1)]
    cleaned, valid, invalid, trimmed = rag_chat.sanitize_document_answer(answer, sources)
    assert cleaned == f"Ý có bằng chứng [{allowed_ref}]."
    assert valid == [allowed_ref]
    assert invalid == [allowed_ref + 1]
    assert trimmed is True
    assert "nguồn không hợp lệ" not in cleaned
