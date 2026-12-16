# Local Document AI

Chat với PDF trên máy cá nhân bằng React, FastAPI, ChromaDB và Qwen2.5 qua Ollama. Ứng dụng trả lời câu hỏi từ tài liệu, hiển thị trang nguồn và chọn cách xử lý phù hợp với câu hỏi về mục lục hoặc toàn bộ tài liệu.

![Minh họa giao diện với tài liệu mẫu](assets/ui-preview.svg)

![Sơ đồ kiến trúc Local Document AI](assets/architecture.svg)

## Tính năng

- Upload PDF có lớp văn bản, tối đa **40 MiB/tệp**; lập chỉ mục nền.
- Hỏi nội dung cụ thể bằng hybrid RAG: E5 + BM25 + weighted RRF, chọn tối đa 8 đoạn cho Qwen (`temperature=0.2`).
- Hỏi chương/mục lục từ bookmark PDF hoặc heading suy ra; trả danh sách theo trang, không bị giới hạn 8 đoạn.
- Tóm tắt toàn tài liệu theo từng chương; cache tóm tắt chương trong SQLite để các lần sau nhanh hơn.
- Chọn Tự động, Theo tài liệu, Tài liệu + AI, hoặc Kiến thức AI. Phần kiến thức AI bổ sung được tách khỏi nội dung PDF.
- Xem nguồn trích dẫn theo tên PDF và trang; lưu lịch sử chat trên máy.

## Yêu cầu

- Windows và PowerShell (các lệnh bên dưới dành cho Windows).
- Python 3.11+ với `py` hoặc `python` trong PATH; Node.js 20.19+ hoặc 22.12+ và npm.
- [Ollama](https://ollama.com/download) chạy cục bộ với model `qwen2.5:3b`.
- Dung lượng đĩa/RAM đủ cho model E5, Ollama và tài liệu. Lần chạy đầu tải model E5 từ Hugging Face; sau khi đã cache model, ứng dụng xử lý PDF và câu hỏi cục bộ.

## Cài và chạy

Clone repo và mở PowerShell ở thư mục gốc:

```powershell
git clone https://github.com/duonggialai/LocalDocumentAI.git
cd LocalDocumentAI
```

Tải Qwen một lần:

```powershell
ollama pull qwen2.5:3b
```

Terminal 1 — backend:

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements_phase5.txt
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Terminal 2 — frontend (bắt đầu lại từ thư mục gốc của repo):

```powershell
cd frontend
npm ci
npm run dev
```

Mở [http://127.0.0.1:5173](http://127.0.0.1:5173). FastAPI có trang thử API tại [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Giữ hai terminal chạy; Ollama cũng cần đang hoạt động. `npm ci` dùng `package-lock.json` được commit trong repo.

## Cách dùng

Chọn hoặc tải PDF ở thanh bên, chờ thông báo chuẩn bị xong, rồi hỏi: “Chương 3 trình bày gì?”, “Tài liệu này có những chương chính nào?” hoặc “Tóm tắt toàn bộ tài liệu”. Mở phần nguồn để xem đoạn được dùng và trang PDF. Nếu chỉ muốn hỏi kiến thức chung, chọn “Kiến thức AI”; chế độ này không cần chọn PDF.

| Câu hỏi | Cách xử lý |
|---|---|
| Nội dung cụ thể trong PDF | Hybrid RAG → tối đa 8 chunks → Qwen và nguồn PDF. |
| Chương/mục lục/cấu trúc | Đọc outline PDF, trả toàn bộ mục tương ứng. |
| Tóm tắt toàn tài liệu | Tóm tắt theo chương khi cần → cache SQLite → Qwen tổng hợp. |
| Kiến thức AI | Qwen trực tiếp, không dùng nguồn PDF. |

Router dựa trên các mẫu câu đã định nghĩa trong code; câu hỏi diễn đạt khác có thể được đưa về RAG thông thường. Citation kiểm tra số nguồn có tồn tại trong ngữ cảnh, chưa xác minh rằng từng nhận định thực sự được trang PDF hỗ trợ. Tóm tắt chương dùng mẫu văn bản giới hạn theo trang, vì vậy hãy đối chiếu PDF khi cần độ chính xác cao.

## Cấu trúc repo

```text
backend/   FastAPI, xử lý PDF, retrieval, chat, tests
frontend/  React, Vite, giao diện và package-lock.json
assets/    Hình minh họa dùng trong README
data/      Dữ liệu chạy cục bộ, được Git bỏ qua
```

[Hướng dẫn backend](backend/README.md) ghi API, biến môi trường và test. [Hướng dẫn frontend](frontend/README.md) ghi cách build, proxy và các tình huống lỗi thường gặp.

## Kiểm thử

Trong `backend/` chạy `.\.venv\Scripts\python.exe -m pytest tests -q`. Trong `frontend/` chạy `npm run build`.

Tests tự động kiểm tra API, router, citation và cache bằng mock; chúng không đo độ đúng của câu trả lời trên PDF thực hoặc chất lượng của Qwen. Nên thử câu hỏi trên tài liệu riêng trước khi dùng kết quả.

## Dữ liệu, quyền riêng tư và giới hạn

`data/raw/` chứa PDF, `data/chroma_e5_small/` chứa vector index, `data/chat_history.sqlite3` chứa lịch sử và tóm tắt chương. `.gitignore` bỏ qua nội dung `data/` (trừ `.gitkeep`), môi trường `.venv`, `node_modules`, build output và file `.env`. Kiểm tra danh sách file đã stage bằng `git diff --cached --name-only` trước mỗi commit.

Ứng dụng dành cho **một người dùng trên máy cá nhân** và bind ở `127.0.0.1`; chưa có tài khoản/HTTPS. Chỉ hỗ trợ PDF có text; PDF scan, bảng/hình phức tạp chưa được OCR/xử lý đầy đủ. Job index nằm trong bộ nhớ nên có thể mất nếu backend tắt giữa chừng; tải lại PDF để làm lại. Chat chưa dùng lịch sử làm ngữ cảnh đa lượt.

## Giấy phép

Repo hiện chưa có file `LICENSE`. Chủ repo có thể chọn và thêm giấy phép phù hợp nếu muốn người khác sử dụng hoặc đóng góp. Không đưa PDF cá nhân hoặc lịch sử chat vào commit.

## Cập nhật repo trên GitHub

Repo đã có remote `origin` là [duonggialai/LocalDocumentAI](https://github.com/duonggialai/LocalDocumentAI) và nhánh chính `main`. Sau khi sửa mã nguồn, chạy ở thư mục gốc:

```powershell
git status --short
git add README.md backend/README.md frontend/README.md
git diff --cached --name-only
git commit -m "Update documentation"
git push origin main
```

Ví dụ trên chỉ stage ba README; nếu sửa file khác, thêm đúng file đó vào lệnh `git add`. Trước khi commit, xác nhận không có nội dung `data/` ngoài `.gitkeep`, `.venv/`, `node_modules/`, `.env` hay PDF riêng.
