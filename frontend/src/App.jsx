import React, { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api.js'

function MarkedAnswer({ text }) {
  return (text || '').split(/(\[\d+\])/g).map((piece, i) =>
    /^\[\d+\]$/.test(piece)
      ? <span className="citation" key={i}>{piece}</span>
      : <span key={i}>{piece}</span>
  )
}

function SourceCard({ source, document }) {
  const canOpen = !!document?.pdf_available
  const url = `/api/documents/${encodeURIComponent(document?.id || '')}/file#page=${source.page}`
  return (
    <div className="source" key={source.ref}>
      <div className="source-head">
        <span className="source-id">[{source.ref}]</span>
        <span className="source-name">{source.filename} · Trang {source.page}</span>
      </div>
      <p>{source.context_excerpt || source.excerpt}</p>
      {source.truncated && <small>Đoạn nguồn đã bị cắt theo giới hạn ngữ cảnh.</small>}
      {canOpen && <a href={url} target="_blank" rel="noreferrer">Mở PDF tại trang {source.page} ↗</a>}
    </div>
  )
}

function Message({ item, document }) {
  const [expanded, setExpanded] = useState(false)
  return (
    <article className="chat-pair">
      <div className="question-bubble">{item.question}</div>
      <div className="assistant-message">
        <div className="message-heading"><span className="bot-dot" /> Local AI</div>
        <div className="answer"><MarkedAnswer text={item.answer}/></div>
        {item.warnings?.map((w, i) => <div key={i} className="warning">⚠ {w}</div>)}
        {!!item.sources?.length && <div className="sources-box">
          <button className="source-toggle" type="button" onClick={() => setExpanded(!expanded)}>
            {expanded ? '▾' : '▸'} Nguồn tài liệu ({item.sources.length})
            <span>{expanded ? 'Thu gọn' : 'Xem nguồn'}</span>
          </button>
          {expanded && <div className="sources-list">
            {item.sources.map((s) => <SourceCard key={`${item.id}-${s.ref}`} source={s} document={document} />)}
            <div className="footnote">ID nguồn đã được kiểm tra. Hãy đối chiếu đoạn nguồn bên trên: hệ thống chưa khẳng định tự động rằng mọi phát biểu đều được nguồn hỗ trợ.</div>
          </div>}
        </div>}
      </div>
    </article>
  )
}

export default function App() {
  const [docs, setDocs] = useState([])
  const [selected, setSelected] = useState('')
  const [messages, setMessages] = useState([])
  const [draft, setDraft] = useState('')
  const [busy, setBusy] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [indexJob, setIndexJob] = useState(null)
  const [learningMode, setLearningMode] = useState('auto')
  const [error, setError] = useState('')
  const fileRef = useRef(null)
  const endRef = useRef(null)
  const selectedRef = useRef('')
  const document = docs.find(d => d.id === selected)
  const locked = busy || uploading
  const indexing = !!indexJob && ['queued', 'processing'].includes(indexJob.status)

  const refreshDocuments = useCallback(async (preferred) => {
    const result = await api('/documents')
    setDocs(result.documents)
    setSelected(prev => {
      const wanted = preferred || prev
      return result.documents.some(d => d.id === wanted) ? wanted : (result.documents[0]?.id || '')
    })
  }, [])

  useEffect(() => {
    async function init() {
      try { await refreshDocuments() }
      catch (e) { setError(e.message) }
    }
    init()
  }, [refreshDocuments])

  useEffect(() => {
    if (!indexJob || !['queued', 'processing'].includes(indexJob.status)) return undefined
    let cancelled = false
    const timer = window.setTimeout(async () => {
      try {
        const next = await api(`/jobs/${encodeURIComponent(indexJob.id)}`)
        if (cancelled) return
        setIndexJob(next)
        if (next.status === 'completed') {
          await refreshDocuments(next.result?.document_id)
          if (!cancelled && next.result?.duplicate) {
            setError('Tài liệu này đã có trong cơ sở dữ liệu; không lập chỉ mục lại.')
          } else if (!cancelled && next.result?.low_text_pages?.length) {
            setError(`Đã tải PDF. Cần kiểm tra trang ít văn bản: ${next.result.low_text_pages.join(', ')}.`)
          }
        }
      } catch (e) {
        if (!cancelled) setError(e.message)
      }
    }, 650)
    return () => { cancelled = true; window.clearTimeout(timer) }
  }, [indexJob, refreshDocuments])

  useEffect(() => {
    selectedRef.current = selected
    setMessages([])
    if (!selected) return
    let cancelled = false
    api(`/history/${encodeURIComponent(selected)}`).then(data => {
      if (!cancelled) setMessages(data.messages)
    }).catch(e => { if (!cancelled) setError(e.message) })
    return () => { cancelled = true }
  }, [selected])

  useEffect(() => { endRef.current?.scrollIntoView({ behavior: 'smooth' }) }, [messages, busy])

  async function upload(file) {
    if (!file || locked) return
    setError('')
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setError('Chỉ hỗ trợ tài liệu PDF có lớp văn bản.')
      return
    }
    if (file.size > 40 * 1024 * 1024) {
      setError('PDF phải nhỏ hơn hoặc bằng 40 MB.')
      return
    }
    setUploading(true)
    try {
      const form = new FormData()
      form.append('file', file)
      const data = await api('/documents', { method: 'POST', body: form })
      setIndexJob(data)
    } catch (e) { setError(e.message) }
    finally { setUploading(false); if (fileRef.current) fileRef.current.value = '' }
  }

  async function ask(e) {
    e.preventDefault()
    const question = draft.trim()
    if ((!document && learningMode !== 'ai_knowledge') || !question || locked) return
    const docId = document?.id || null
    setDraft('')
    setBusy(true)
    setError('')
    try {
      const response = await api('/chat', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ document_id: docId, question, lexical_weight: 0.8, mode: learningMode }),
      })
      if (learningMode === 'ai_knowledge' || selectedRef.current === docId) setMessages(prev => [...prev, response])
    } catch (e) {
      setDraft(question)
      setError(e.message)
    } finally { setBusy(false) }
  }

  async function clearHistory() {
    if (!selected || locked) return
    if (!window.confirm('Xóa lịch sử hỏi đáp của tài liệu này?')) return
    try {
      await api(`/history/${encodeURIComponent(selected)}`, { method: 'DELETE' })
      setMessages([])
    } catch (e) { setError(e.message) }
  }

  async function removeDocument() {
    if (!selected || locked) return
    if (!window.confirm(`Xóa "${document.filename}" khỏi chỉ mục và lịch sử chat?`)) return
    const id = selected
    try {
      setError('')
      await api(`/documents/${encodeURIComponent(id)}`, { method: 'DELETE' })
      await refreshDocuments()
    } catch (e) { setError(e.message) }
  }

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-icon">✦</div><div><strong>Local Document AI</strong><small>Hỏi đáp PDF trên máy</small></div></div>
      <div className="library-head"><span>Tài liệu</span><span>{docs.length}</span></div>
      <button type="button" className="upload-btn" onClick={() => fileRef.current?.click()} disabled={locked || indexing}>
        <span>＋</span> Tải PDF
      </button>
      <input ref={fileRef} className="sr-only" type="file" accept="application/pdf,.pdf" onChange={e => upload(e.target.files?.[0])} />
      {(indexing || indexJob?.status === 'failed') && <div className={'upload-state ' + indexJob.status} aria-live="polite">
        {indexing && <span>Đang chuẩn bị tài liệu…</span>}
        {indexJob.status === 'failed' && <small>{indexJob.error}</small>}
      </div>}
      <div className="document-list">
        {docs.map(doc => <button type="button" disabled={locked} key={doc.id}
          className={'doc-item ' + (selected === doc.id ? 'active' : '')}
          onClick={() => setSelected(doc.id)}>
            <span className="doc-icon">PDF</span>
            <span className="doc-details"><b title={doc.filename}>{doc.filename}</b><small>{doc.page_count} trang</small></span>
          </button>)}
        {!docs.length && <p className="empty-docs">Chưa có tài liệu. Tải PDF để bắt đầu hoặc dùng chỉ mục từ Giai đoạn 3.</p>}
      </div>
    </aside>

    <main className="workspace">
      <header className="topbar">
        <h1>{document ? document.filename : 'Hỏi đáp tài liệu'}</h1>
        <div className="top-actions">
          {document && <>
            <button type="button" disabled={locked} onClick={clearHistory} title="Xóa lịch sử">Xóa chat</button>
            <button type="button" disabled={locked} onClick={removeDocument} title="Xóa tài liệu">Xóa PDF</button>
          </>}
        </div>
      </header>
      {error && <div className="error-bar" role="alert"><span>{error}</span><button type="button" onClick={() => setError('')}>✕</button></div>}
      <div className="chat-region">
        {!messages.length && !busy && <div className="welcome">
          <div className="welcome-icon">✦</div>
          <h2>{document ? 'Bạn muốn tìm hiểu điều gì?' : 'Bắt đầu với một tài liệu PDF'}</h2>
          <p>{document ? 'Hỏi theo nội dung, chương hoặc bản tóm tắt. Nguồn PDF được hiển thị khi cần kiểm chứng.' : 'Chọn tài liệu bên trái hoặc tải PDF mới để bắt đầu.'}</p>
          {document && <div className="suggestions">
            {['Tài liệu này có những chương chính nào?', 'Tóm tắt toàn bộ tài liệu', 'Khái niệm quan trọng nào được đề cập?'].map(x =>
              <button type="button" key={x} onClick={() => setDraft(x)}>{x} <span>↗</span></button>)}
          </div>}
        </div>}
        <div className="messages">{messages.map(m => <Message key={m.id} item={m} document={document} />)}
          {busy && <div className="thinking"><span className="spinner" /> Đang trả lời…</div>}
          <div ref={endRef} />
        </div>
      </div>
      <div className="composer-wrap">
        <form className="composer" onSubmit={ask}>
          <select className="mode-select" value={learningMode} disabled={locked} onChange={e => setLearningMode(e.target.value)} aria-label="Chế độ trả lời">
            <option value="auto">Tự động</option>
            <option value="document_only">Theo tài liệu</option>
            <option value="hybrid_learning">Tài liệu + AI</option>
            <option value="ai_knowledge">Kiến thức AI</option>
          </select>
          <textarea value={draft} onChange={e => setDraft(e.target.value)} disabled={(!document && learningMode !== 'ai_knowledge') || locked}
            rows={2} placeholder={document || learningMode === 'ai_knowledge' ? 'Nhập câu hỏi...' : 'Hãy chọn tài liệu hoặc chuyển sang Kiến thức AI'}
            onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); ask(e) } }} />
          <button type="submit" disabled={!draft.trim() || (!document && learningMode !== 'ai_knowledge') || locked} aria-label="Gửi câu hỏi">➤</button>
        </form>
      </div>
    </main>
  </div>
}
