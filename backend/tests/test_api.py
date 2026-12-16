"""Local offline integration tests: stub Chroma / embedder / Ollama, real PyMuPDF."""
import io
from pathlib import Path
import time
from types import SimpleNamespace

import pymupdf
import pytest
from fastapi.testclient import TestClient

import api


class FakeVectors:
    def __init__(self, count):
        self.data = [[0.01] * 384 for _ in range(count)]
        self.shape = (count, 384)

    def __getitem__(self, key):
        s = FakeVectors(0)
        s.data = self.data[key]
        s.shape = (len(s.data), 384)
        return s

    def tolist(self):
        return self.data


class FakeEmbedder:
    def encode(self, texts, **kwargs):
        return FakeVectors(len(texts))


class FakeCollection:
    def __init__(self):
        self.items = {}

    def count(self):
        return len(self.items)

    def get(self, where=None, include=None):
        rows = [(i, x) for i, x in self.items.items() if not where or all(x['meta'].get(k) == v for k, v in where.items())]
        return {'ids': [i for i, _ in rows], 'documents': [x['text'] for _, x in rows], 'metadatas': [x['meta'] for _, x in rows]}

    def upsert(self, ids, embeddings, documents, metadatas):
        for i, t, m in zip(ids, documents, metadatas):
            self.items[i] = {'text': t, 'meta': m}

    def delete(self, where):
        for k in list(self.items):
            if all(self.items[k]['meta'].get(field) == val for field, val in where.items()):
                del self.items[k]


class FakeLLM:
    def chat(self, **kwargs):
        return SimpleNamespace(message=SimpleNamespace(content="Thông tin được lấy từ tài liệu [NGUỒN 1]."), eval_count=20)


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(api, 'DATA', tmp_path)
    monkeypatch.setattr(api, 'RAW_DIR', tmp_path / 'raw')
    monkeypatch.setattr(api, 'PROCESSED_DIR', tmp_path / 'processed')
    monkeypatch.setattr(api, 'HISTORY_DB', tmp_path / 'history.db')
    collection = FakeCollection()
    monkeypatch.setattr(api, 'get_collection', lambda: collection)
    monkeypatch.setattr(api, 'get_embedder', lambda: FakeEmbedder())
    monkeypatch.setattr(api, 'get_ollama', lambda: FakeLLM())
    monkeypatch.setattr(api, 'retrieve', lambda collection, chunks, where, question, model, **kwargs:
                        {'hybrid': [x.id for x in chunks]})
    return TestClient(api.app), collection


def make_pdf():
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Digital image processing applies to medicine and MRI.")
    out = pdf.tobytes()
    pdf.close()
    return out


def make_outline_pdf():
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Chương một trình bày nền tảng.")
    page = pdf.new_page()
    page.insert_text((72, 72), "Chương hai trình bày ứng dụng.")
    pdf.set_toc([
        [1, "Chương 1: Nền tảng", 1],
        [1, "Chương 2: Ứng dụng", 2],
    ])
    out = pdf.tobytes()
    pdf.close()
    return out


def wait_for_index(client, job_id):
    for _ in range(100):
        response = client.get(f'/api/jobs/{job_id}')
        assert response.status_code == 200, response.text
        job = response.json()
        if job['status'] == 'completed':
            return job['result']
        if job['status'] == 'failed':
            pytest.fail(job['error'])
        time.sleep(0.01)
    pytest.fail('Index job did not finish in time')


def test_healthy_and_upload_chat_history_delete(env):
    client, collection = env
    assert client.get('/api/health').json()['vectors'] == 0
    pdf = make_pdf()
    upload = client.post('/api/documents', files={'file': ('lesson.pdf', pdf, 'application/pdf')})
    assert upload.status_code == 202, upload.text
    indexed = wait_for_index(client, upload.json()['id'])
    doc = indexed['document_id']
    assert indexed['chunk_count'] == 1
    assert client.get('/api/documents').json()['documents'][0]['pdf_available'] is True
    duplicate = client.post('/api/documents', files={'file': ('lesson.pdf', pdf, 'application/pdf')})
    assert duplicate.status_code == 202
    assert wait_for_index(client, duplicate.json()['id'])['duplicate'] is True
    answer = client.post('/api/chat', json={'document_id': doc, 'question': 'Y tế?'})
    assert answer.status_code == 200, answer.text
    data = answer.json()
    assert '[1]' in data['answer'] and '[NGUỒN 1]' not in data['answer']
    assert data['sources'][0]['cited'] is True
    assert data['sources'][0]['page'] == 1
    assert data['sources'][0]['context_excerpt'].startswith('Digital image processing')
    assert data['retrieval_config']['top_k'] == 8
    assert data['retrieval_config']['candidate_k'] == 1
    assert data['temperature'] == 0.2
    assert data['citation_validation']['valid_source_refs'] == [1]
    assert data['route'] == 'document_only'
    assert len(client.get(f'/api/history/{doc}').json()['messages']) == 1
    assert client.get(f'/api/documents/{doc}/file').status_code == 200
    assert client.delete(f'/api/documents/{doc}').status_code == 200
    assert collection.count() == 0
    assert client.get(f'/api/history/{doc}').json()['messages'] == []


def test_bad_upload_and_no_document(env):
    client, _ = env
    assert api.MAX_UPLOAD_BYTES == 40 * 1024 * 1024
    assert client.post('/api/documents', files={'file': ('oops.txt', b'hello', 'text/plain')}).status_code == 400
    assert client.post('/api/documents', files={'file': ('oops.pdf', b'hello', 'application/pdf')}).status_code == 400
    assert client.post('/api/chat', json={'document_id': 'not-a-real-id', 'question': 'Hello'}).status_code == 404
    assert client.post('/api/chat', json={'document_id': 'not-a-real-id', 'question': '   '}).status_code == 400


def test_clear_history_does_not_delete_vectors(env):
    client, collection = env
    upload = client.post('/api/documents', files={'file': ('lesson.pdf', make_pdf(), 'application/pdf')})
    doc = wait_for_index(client, upload.json()['id'])['document_id']
    client.post('/api/chat', json={'document_id': doc, 'question': 'What is MRI?'})
    assert client.delete(f'/api/history/{doc}').status_code == 200
    assert collection.count() == 1
    assert len(client.get(f'/api/history/{doc}').json()['messages']) == 0


def test_ai_knowledge_mode_can_run_without_a_document(env):
    client, _ = env
    response = client.post('/api/chat', json={
        'question': 'Giải thích overfitting dễ hiểu.', 'mode': 'ai_knowledge'
    })
    assert response.status_code == 200, response.text
    data = response.json()
    assert data['route'] == 'ai_knowledge'
    assert data['document_id'] is None
    assert data['sources'] == []
    assert data['retrieval_config']['top_k'] == 0


def test_outline_questions_use_all_pdf_toc_entries_without_rag(env):
    client, _ = env
    upload = client.post('/api/documents', files={
        'file': ('outline.pdf', make_outline_pdf(), 'application/pdf')
    })
    doc = wait_for_index(client, upload.json()['id'])['document_id']

    response = client.post('/api/chat', json={
        'document_id': doc, 'question': 'Tài liệu này có những chương chính nào?'
    })
    assert response.status_code == 200, response.text
    data = response.json()
    assert data['task'] == 'document_outline'
    assert data['outline_method'] == 'pdf_toc'
    assert data['sources'] == []
    assert data['retrieval_config']['top_k'] == 0
    assert 'Chương 1: Nền tảng — trang 1' in data['answer']
    assert 'Chương 2: Ứng dụng — trang 2' in data['answer']

    outline = client.get(f'/api/documents/{doc}/outline')
    assert outline.status_code == 200
    assert outline.json()['entries'] == [
        {'level': 1, 'title': 'Chương 1: Nền tảng', 'page': 1},
        {'level': 1, 'title': 'Chương 2: Ứng dụng', 'page': 2},
    ]


def test_hierarchical_summary_lazily_caches_each_chapter(env, monkeypatch):
    client, _ = env
    upload = client.post('/api/documents', files={
        'file': ('outline.pdf', make_outline_pdf(), 'application/pdf')
    })
    doc = wait_for_index(client, upload.json()['id'])['document_id']
    calls = []

    class CountingLLM:
        def chat(self, **kwargs):
            calls.append(kwargs)
            system = kwargs['messages'][0]['content']
            if system == api.SECTION_SUMMARY_SYSTEM_PROMPT:
                content = 'Phần này trình bày nội dung chính của chương.'
            else:
                content = 'Tài liệu gồm nền tảng [1] và ứng dụng [2].'
            return SimpleNamespace(message=SimpleNamespace(content=content), eval_count=20)

    llm = CountingLLM()
    monkeypatch.setattr(api, 'get_ollama', lambda: llm)
    first = client.post('/api/chat', json={
        'document_id': doc, 'question': 'Tóm tắt toàn bộ tài liệu'
    })
    assert first.status_code == 200, first.text
    first_data = first.json()
    assert first_data['task'] == 'hierarchical_summary'
    assert first_data['hierarchy'] == {'section_count': 2, 'cached_section_count': 0}
    assert '[1]' in first_data['answer'] and '[2]' in first_data['answer']
    assert len(calls) == 3  # two chapter maps, then one document reducer

    calls.clear()
    second = client.post('/api/chat', json={
        'document_id': doc, 'question': 'Tóm tắt toàn bộ tài liệu'
    })
    assert second.status_code == 200, second.text
    assert second.json()['hierarchy'] == {'section_count': 2, 'cached_section_count': 2}
    assert len(calls) == 1  # reducer only; chapter summaries came from SQLite cache


def test_overview_questions_use_a_shorter_generation_limit():
    assert api.answer_token_limit('Tài liệu này có những khái niệm quan trọng nào?') == 220
    assert api.answer_token_limit('Giải thích kỹ công thức trong tài liệu.') == api.CHAT_NUM_PREDICT


def test_document_task_router_recognizes_outline_questions():
    assert api.route_document_task('Tài liệu này có những chương chính nào?') == 'document_outline'
    assert api.route_document_task('Mục lục tài liệu gồm những phần nào?') == 'document_outline'
    assert api.route_document_task('Cấu trúc của tài liệu này ra sao?') == 'document_outline'
    assert api.route_document_task('Tài liệu gồm những phần nào?') == 'document_outline'
    assert api.route_document_task('Tóm tắt toàn bộ tài liệu') == 'hierarchical_summary'
    assert api.route_document_task('Chương 3 giải thích điều gì?') == 'rag'
