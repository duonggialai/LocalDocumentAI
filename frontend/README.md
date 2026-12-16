# Frontend

Giao diện React + Vite cho Local Document AI. Xem [README dự án](../README.md) để cài backend và Ollama trước.

## Chạy cục bộ

Yêu cầu Node.js 20.19+ hoặc 22.12+ và npm. Mở PowerShell trong thư mục `frontend`:

```powershell
npm ci
npm run dev
```

Mở [http://127.0.0.1:5173](http://127.0.0.1:5173). Vite proxy `/api` tới FastAPI tại `127.0.0.1:8000`; port 5173 được cố định trong `vite.config.js`.

## Trải nghiệm

Thanh bên chọn/tải PDF và hiển thị số trang. Ô nhập câu hỏi có bốn chế độ: Tự động, Theo tài liệu, Tài liệu + AI, Kiến thức AI. Chat hiển thị câu trả lời cùng nguồn PDF và link mở trang tương ứng. Upload chạy nền; giao diện hiển thị trạng thái ngắn trong lúc chuẩn bị tài liệu. Phân loại câu hỏi và tính toán retrieval nằm ở backend.

![Luồng ứng dụng và bốn nhánh trả lời](../assets/architecture.svg)

## Build

```powershell
npm run build
npm run preview
```

Build nằm trong `dist/` và đã được Git bỏ qua. Preview giao diện vẫn cần backend ở cổng 8000; frontend không có API độc lập.

## Cấu trúc

| File | Vai trò |
|---|---|
| `src/App.jsx` | Giao diện tài liệu, chat, nguồn, upload và chế độ trả lời. |
| `src/api.js` | Hàm `fetch` và thông báo lỗi API. |
| `src/style.css` | Thiết kế responsive của giao diện. |
| `vite.config.js` | Host, port và proxy API. |

Nếu trang không tải tài liệu, kiểm tra `http://127.0.0.1:8000/api/health` và terminal backend. Nếu Vite cảnh báo phiên bản Node, nâng Node lên phiên bản yêu cầu ở trên. PDF lớn hơn 40 MiB bị từ chối cả trên giao diện lẫn API.
