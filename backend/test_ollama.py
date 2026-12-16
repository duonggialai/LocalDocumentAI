
from ollama import Client

# 1. Kết nối tới Ollama server chạy trên máy
client = Client(host="http://localhost:11434")

# 2. Gửi câu hỏi tới mô hình Qwen2.5 3B
response = client.chat(
    model="qwen2.5:3b",
   messages=[
    {
        "role": "system",
        "content": (
            "Bạn là trợ lý AI chuyên trả lời bằng tiếng Việt. "
            "BẮT BUỘC chỉ sử dụng tiếng Việt trong toàn bộ câu trả lời. "
            "Không sử dụng tiếng Trung hoặc chữ Hán. "
            "Giải thích rõ ràng, chính xác và dễ hiểu."
        )
    },
    {
        "role": "user",
        "content": (
            "Hãy giải thích RAG là gì bằng tiếng Việt. "
            "Trả lời trong 3 câu, hoàn toàn bằng tiếng Việt."
        )
    }
],
options={
    "num_ctx": 2048,
    "num_predict": 200,
    "temperature": 0.2
}
)

# 3. Hiển thị câu trả lời
print("\n=== CAU TRA LOI ===")
print(response.message.content)

# 4. Thống kê hiệu năng
total_seconds = (response.total_duration or 0) / 1e9
tokens = response.eval_count or 0
generation_seconds = (response.eval_duration or 0) / 1e9

print("\n=== HIEU NANG ===")
print(f"Tong thoi gian: {total_seconds:.2f} giay")
print(f"So token sinh ra: {tokens}")

if generation_seconds > 0:
    speed = tokens / generation_seconds
    print(f"Toc do: {speed:.2f} tokens/giay")
