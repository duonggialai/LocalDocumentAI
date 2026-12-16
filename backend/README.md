# Backend

FastAPI phục vụ upload PDF, lập chỉ mục, chat và lịch sử. Xem [README dự án](../README.md) để biết yêu cầu hệ thống và cách chạy cả ứng dụng.

## Cài đặt từ checkout mới

Chạy trong thư mục `backend` bằng PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements_phase5.txt
ollama pull qwen2.5:3b
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

`requirements_phase5.txt` chứa cả thư viện runtime và test. E5 (`intfloat/multilingual-e5-small`) được tải và cache lần đầu sử dụng. Backend không cần token API bên ngoài để sinh câu trả lời.

## API

API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

| Endpoint | Method | Công dụng |
|---|---|---|
| `/api/health` | GET | Trạng thái Chroma và cấu hình embedding. |
| `/api/documents` | GET | Liệt kê PDF đã index. |
| `/api/documents` | POST | Upload multipart field `file` (PDF ≤40 MiB), trả `202` cùng job ID. |
| `/api/jobs/{job_id}` | GET | Trạng thái lập chỉ mục. |
| `/api/documents/{id}/file` | GET | Mở PDF gốc nếu còn trên máy. |
| `/api/documents/{id}/outline` | GET | Outline PDF gồm cấp độ, tiêu đề, trang. |
| `/api/documents/{id}` | DELETE | Xóa index, cache, lịch sử và PDF do web upload. |
| `/api/chat` | POST | Route câu hỏi và trả câu trả lời. |
| `/api/history/{id}` | GET, DELETE | Xem/xóa lịch sử của một tài liệu. |

Ví dụ chat theo PDF (thay ID mẫu bằng `id` từ `GET /api/documents`):

```json
{
  "document_id": "0123456789ab",
  "question": "Tài liệu này có những chương chính nào?",
  "mode": "auto",
  "lexical_weight": 0.8
}
```

`mode` nhận `auto`, `document_only`, `hybrid_learning` hoặc `ai_knowledge`. Chế độ AI knowledge có thể bỏ `document_id`. Chat theo PDF dùng Top-10 ứng viên, tối đa 8 chunks (800 ký tự mỗi chunk) và `temperature=0.2`. Câu hỏi mục lục dùng outline, còn tóm tắt toàn bộ dùng tóm tắt chương cache; hai nhánh này không áp dụng Top-8.

## Lưu trữ và cấu hình

- Vector index: `../data/chroma_e5_small/` (ChromaDB).
- PDF upload: `../data/raw/`; JSON extract tùy chọn: `../data/processed/`.
- Lịch sử, outline, tóm tắt chương: `../data/chat_history.sqlite3`.
- Upload index bằng một worker; job đang chạy/chờ tối đa ba, lưu trạng thái trong RAM.

Biến môi trường đặt trong terminal **trước khi** chạy Uvicorn; app không tự đọc file `.env`:

| Biến | Mặc định | Công dụng |
|---|---|---|
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Địa chỉ Ollama. |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Model sinh câu trả lời. |
| `EMBEDDING_DEVICE` | `auto` | `cuda` nếu PyTorch nhận GPU, nếu không dùng CPU. |
| `EMBEDDING_BATCH_SIZE` | 16 GPU / 8 CPU | Số đoạn embedding mỗi batch. |
| `SAVE_PROCESSED_JSON` | `0` | Đặt `1` để lưu pages/chunks JSON phục vụ debug. |

Chạy một Uvicorn worker để tránh nhiều bản model cùng chiếm RAM/VRAM. Nếu GPU thiếu bộ nhớ, thử `EMBEDDING_DEVICE=cpu`.

## CLI và kiểm thử

Các script `process_pdf.py`, `build_index.py`, `search_index.py`, `hybrid_search.py`, `rag_chat.py` phục vụ kiểm tra từng phần độc lập với web. CLI có thể dùng tham số khác cấu hình web.

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe rag_chat.py --query "Tài liệu nói gì về RAG?" --dry-run
```

Bộ test có 1.000 biến thể định tuyến/citation và test tích hợp dùng mock. Test pass không chứng minh độ chính xác ngữ nghĩa trên PDF thật. Nội dung nguồn là metadata từ PDF; bộ lọc citation chỉ kiểm tra ID có tồn tại, người dùng vẫn cần đối chiếu trang gốc.

## Lỗi thường gặp

- `ModuleNotFoundError`: cài requirements vào đúng `backend/.venv` và chạy lệnh từ thư mục `backend`.
- `/api/health` trả 503: kiểm tra thư mục `data/chroma_e5_small/` và log Chroma; không xóa index trước khi xác định nguyên nhân.
- Lỗi kết nối Ollama: mở Ollama, chạy `ollama list`, kiểm tra có `qwen2.5:3b`.
- PDF scan không trích được chữ: hiện chưa có OCR.
