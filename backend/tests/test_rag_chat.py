import contextlib
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hybrid_search
from hybrid_search import Chunk
import rag_chat
from api import route_query


class RagStage4Tests(unittest.TestCase):
    def setUp(self):
        self.chunks = {
            "d_p18": Chunk("d_p18", "Ảnh MRI được sử dụng trong y tế.",
                          {"source": "Sample.pdf", "page_number": 18}),
            "d_p13": Chunk("d_p13", "Chụp cắt lớp CAT trong y học.",
                          {"source": "Sample.pdf", "page_number": 13}),
        }

    def test_context_has_exact_file_page_and_text(self):
        ctx, sources = rag_chat.build_context(list(self.chunks), self.chunks, 2)
        self.assertIn("[NGUỒN 1]", ctx)
        self.assertEqual([s["page_number"] for s in sources], [18, 13])
        self.assertEqual(sources[0]["source"], "Sample.pdf")
        self.assertEqual(sources[0]["ref"], 1)

    def test_source_number_is_not_pdf_page(self):
        _, sources = rag_chat.build_context(list(self.chunks), self.chunks, 2)
        self.assertEqual(sources[0]["ref"], 1)
        self.assertNotEqual(sources[0]["ref"], sources[0]["page_number"])

    def test_disallow_invalid_model_citations(self):
        _, sources = rag_chat.build_context(list(self.chunks), self.chunks, 2)
        self.assertEqual(rag_chat.cited_source_numbers("Dựa vào [2], [99], [2]", sources),
                         ([2], [99]))
        rendered = rag_chat.render_answer("Xem [99]", sources)
        self.assertIn(rag_chat.REFUSAL, rendered)
        self.assertIn("Da loai bo phan tra loi", rendered)

    def test_invalid_citation_removes_ungrounded_tail(self):
        _, sources = rag_chat.build_context(list(self.chunks), self.chunks, 2)
        answer, valid, invalid, trimmed = rag_chat.sanitize_document_answer(
            "MRI được dùng trong y tế [1]. CAT dùng trong y học [2]. Ý bịa [99] rồi tiếp tục.",
            sources,
        )
        self.assertEqual(answer, "MRI được dùng trong y tế [1]. CAT dùng trong y học [2].")
        self.assertEqual(valid, [1, 2])
        self.assertEqual(invalid, [99])
        self.assertTrue(trimmed)

    def test_answer_without_grounded_citation_fails_closed(self):
        _, sources = rag_chat.build_context(list(self.chunks), self.chunks, 2)
        answer, valid, invalid, trimmed = rag_chat.sanitize_document_answer(
            "Một khẳng định không có citation.", sources
        )
        self.assertEqual(answer, rag_chat.REFUSAL)
        self.assertEqual(valid, [])
        self.assertEqual(invalid, [])
        self.assertTrue(trimmed)

    def test_reference_dump_after_valid_citation_is_removed(self):
        _, sources = rag_chat.build_context(list(self.chunks), self.chunks, 2)
        dump = ", ".join(f"muc-{index}" for index in range(20))
        answer, valid, invalid, trimmed = rag_chat.sanitize_document_answer(
            f"Khái niệm có bằng chứng [1]. **[2]** {dump}", sources
        )
        self.assertEqual(answer, "Khái niệm có bằng chứng [1].")
        self.assertEqual(valid, [1])
        self.assertEqual(invalid, [])
        self.assertTrue(trimmed)

    def test_truncate_has_indicator(self):
        chunks = {"a": Chunk("a", "x" * 1000, {"source": "S.pdf", "page_number": 1})}
        ctx, sources = rag_chat.build_context(["a"], chunks, 1, 150, 250)
        self.assertTrue(sources[0]["truncated"])
        self.assertEqual(len(sources[0]["text"]), 150)

    def test_missing_or_empty_records_skipped(self):
        chunks = {"a": Chunk("a", "  ", {})}
        _, sources = rag_chat.build_context(["bad", "a"], chunks, 2)
        self.assertEqual(sources, [])

    def test_cli_rejects_invalid_args(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                rag_chat.get_args(["--lexical-weight", "2"])
            with self.assertRaises(SystemExit):
                rag_chat.get_args(["--top-k", "10", "--candidate-k", "5"])

    def test_dry_run_retrieval_no_ollama_call(self):
        fake_st = types.ModuleType("sentence_transformers")
        fake_st.SentenceTransformer = lambda *a, **kw: object()
        ranking = {"hybrid": ["d_p18", "d_p13"],
                   "dense": ["d_p13", "d_p18"],
                   "bm25": ["d_p18", "d_p13"]}
        buf = io.StringIO()
        with (patch.object(rag_chat, "load_engine", return_value=(object(), list(self.chunks.values()), None)),
              patch.object(rag_chat, "retrieve", return_value=ranking),
              patch.dict(sys.modules, {"sentence_transformers": fake_st}),
              contextlib.redirect_stdout(buf)):
            code = rag_chat.main(["--query", "MRI trong y tế?", "--dry-run"])
        self.assertEqual(code, 0)
        self.assertIn("Trang 18", buf.getvalue())
        self.assertIn("Trang 13", buf.getvalue())

    def test_retrieval_exposes_rank_page_and_scores_for_debugging(self):
        class FakeVectors:
            def tolist(self):
                return [[0.1] * 384]

        class FakeEmbedder:
            def encode(self, *_args, **_kwargs):
                return FakeVectors()

        class FakeCollection:
            def query(self, **_kwargs):
                return {"ids": [["d_p18", "d_p13"]], "distances": [[0.2, 0.4]]}

        result = hybrid_search.retrieve(FakeCollection(), list(self.chunks.values()), None,
                                        "MRI trong y tế", FakeEmbedder(), candidate_k=2)
        self.assertEqual(result["hybrid"][0], "d_p18")
        detail = result.diagnostics["hybrid"][0]
        self.assertEqual(detail["page"], 18)
        self.assertEqual(detail["dense_distance"], 0.2)
        self.assertIn("hybrid_score", detail)
        self.assertIn("bm25_score", detail)

    def test_query_router_is_conservative_by_default(self):
        self.assertEqual(route_query("Residual connection là gì?", "auto"), "document_only")
        self.assertEqual(route_query("Theo tài liệu, residual connection là gì?", "auto"), "document_only")
        self.assertEqual(route_query("Giải thích thêm bằng ví dụ thực tế", "auto"), "hybrid_learning")
        self.assertEqual(route_query("Không cần tài liệu, giải thích overfitting", "auto"), "ai_knowledge")

    def test_end_to_end_with_fake_ollama_logs(self):
        fake_st = types.ModuleType("sentence_transformers")
        fake_st.SentenceTransformer = lambda *a, **kw: object()
        fake_ollama = types.ModuleType("ollama")
        class FakeClient:
            def __init__(self, *args, **kwargs):
                pass
            def chat(self, **kwargs):
                self.last_messages = kwargs["messages"]
                return types.SimpleNamespace(
                    message=types.SimpleNamespace(content="Ảnh MRI dùng trong y tế [1]."),
                    eval_count=18, eval_duration=1_000_000_000,
                )
        fake_ollama.Client = FakeClient
        ranking = {"hybrid": ["d_p18", "d_p13"]}
        with tempfile.TemporaryDirectory() as tmp:
            logfile = Path(tmp) / "logs.jsonl"
            buf = io.StringIO()
            with (patch.object(rag_chat, "load_engine", return_value=(object(), list(self.chunks.values()), None)),
                  patch.object(rag_chat, "retrieve", return_value=ranking),
                  patch.dict(sys.modules, {"sentence_transformers": fake_st, "ollama": fake_ollama}),
                  contextlib.redirect_stdout(buf)):
                code = rag_chat.main(["--query", "MRI trong y tế?", "--log", str(logfile)])
            self.assertEqual(code, 0)
            self.assertIn("Sample.pdf | trang PDF 18", buf.getvalue())
            self.assertTrue(logfile.exists())
            self.assertIn('"cited_sources_valid": [1]', logfile.read_text(encoding="utf-8"))

if __name__ == "__main__":
    unittest.main()
