export async function api(path, options = {}) {
  let response
  try {
    response = await fetch(`/api${path}`, options)
  } catch {
    throw new Error('Không kết nối được backend. Hãy kiểm tra FastAPI đang chạy tại 127.0.0.1:8000.')
  }
  let payload
  try {
    payload = await response.json()
  } catch {
    throw new Error(`Máy chủ phản hồi không hợp lệ (HTTP ${response.status}).`)
  }
  if (!response.ok) {
    const detail = payload.detail
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail || payload))
  }
  return payload
}
