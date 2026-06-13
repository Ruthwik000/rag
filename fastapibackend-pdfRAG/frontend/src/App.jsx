import { useState, useEffect } from 'react'
import axios from 'axios'
import './App.css'

const API_BASE_URL = 'http://localhost:8000'

function App() {
  const [query, setQuery] = useState('')
  const [messages, setMessages] = useState([])
  const [loading, setLoading] = useState(false)
  const [apiStatus, setApiStatus] = useState(null)
  const [sessionId, setSessionId] = useState(null)

  useEffect(() => {
    checkApiHealth()
    // Generate session ID on mount
    const newSessionId = generateSessionId()
    setSessionId(newSessionId)
    console.log('Session started:', newSessionId)
  }, [])

  const generateSessionId = () => {
    return 'session_' + Date.now() + '_' + Math.random().toString(36).substr(2, 9)
  }

  const checkApiHealth = async () => {
    try {
      const response = await axios.get(`${API_BASE_URL}/health`)
      setApiStatus(response.data)
    } catch (error) {
      setApiStatus({ status: 'error', message: 'Cannot connect to API' })
    }
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    if (!query.trim()) return

    const userMessage = { type: 'user', text: query }
    setMessages(prev => [...prev, userMessage])
    const currentQuery = query
    setQuery('')
    setLoading(true)

    try {
      const response = await axios.post(`${API_BASE_URL}/ask`, {
        query: currentQuery,
        session_id: sessionId
      })

      const botMessage = {
        type: 'bot',
        question: response.data.question,
        answer: response.data.answer,
        context: response.data.context_used,
        sources: response.data.sources || []
      }
      setMessages(prev => [...prev, botMessage])
      
      // Update session ID if server returned a new one
      if (response.data.session_id && response.data.session_id !== sessionId) {
        setSessionId(response.data.session_id)
      }
    } catch (error) {
      const errorMessage = {
        type: 'error',
        text: error.response?.data?.detail || 'Failed to get response from API'
      }
      setMessages(prev => [...prev, errorMessage])
    } finally {
      setLoading(false)
    }
  }

  const clearConversation = async () => {
    if (window.confirm('Clear conversation history?')) {
      try {
        await axios.post(`${API_BASE_URL}/clear_session?session_id=${sessionId}`)
        setMessages([])
        const newSessionId = generateSessionId()
        setSessionId(newSessionId)
        console.log('New session started:', newSessionId)
      } catch (error) {
        console.error('Failed to clear session:', error)
      }
    }
  }

  return (
    <div className="app">
      <div className="container">
        <header className="header">
          <div className="header-top">
            <div>
              <h1>📄 PDF RAG Chat</h1>
              <p>Ask questions about your PDF document</p>
            </div>
            {messages.length > 0 && (
              <button onClick={clearConversation} className="clear-button" title="Clear conversation">
                🗑️ Clear
              </button>
            )}
          </div>
          {apiStatus && (
            <div className={`status ${apiStatus.status === 'healthy' ? 'healthy' : 'error'}`}>
              {apiStatus.status === 'healthy' ? '🟢' : '🔴'} 
              {apiStatus.status === 'healthy' ? ' API Connected' : ' API Disconnected'}
              {sessionId && <span className="session-info"> | Session: {sessionId.slice(-8)}</span>}
            </div>
          )}
        </header>

        <div className="chat-container">
          {messages.length === 0 ? (
            <div className="empty-state">
              <div className="empty-icon">💬</div>
              <h2>Start a conversation</h2>
              <p>Ask any question about the PDF document</p>
            </div>
          ) : (
            <div className="messages">
              {messages.map((msg, idx) => (
                <div key={idx} className={`message ${msg.type}`}>
                  {msg.type === 'user' && (
                    <div className="message-content">
                      <div className="message-header">
                        <span className="avatar">👤</span>
                        <span className="label">You</span>
                      </div>
                      <div className="message-text">{msg.text}</div>
                    </div>
                  )}
                  {msg.type === 'bot' && (
                    <div className="message-content">
                      <div className="message-header">
                        <span className="avatar">🤖</span>
                        <span className="label">AI Assistant</span>
                      </div>
                      <div className="message-text">{msg.answer}</div>
                      {msg.sources && msg.sources.length > 0 && (
                        <div className="sources">
                          <span className="sources-label">📄 Sources:</span>
                          {msg.sources.map((source, idx) => (
                            <span key={idx} className="source-tag">{source}</span>
                          ))}
                        </div>
                      )}
                      {msg.context && (
                        <details className="context-details">
                          <summary>View Context Used</summary>
                          <div className="context-text">{msg.context}</div>
                        </details>
                      )}
                    </div>
                  )}
                  {msg.type === 'error' && (
                    <div className="message-content error-content">
                      <div className="message-header">
                        <span className="avatar">⚠️</span>
                        <span className="label">Error</span>
                      </div>
                      <div className="message-text">{msg.text}</div>
                    </div>
                  )}
                </div>
              ))}
              {loading && (
                <div className="message bot">
                  <div className="message-content">
                    <div className="message-header">
                      <span className="avatar">🤖</span>
                      <span className="label">AI Assistant</span>
                    </div>
                    <div className="typing-indicator">
                      <span></span>
                      <span></span>
                      <span></span>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        <form className="input-form" onSubmit={handleSubmit}>
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Ask a question about the PDF..."
            disabled={loading}
            className="input-field"
          />
          <button 
            type="submit" 
            disabled={loading || !query.trim()}
            className="send-button"
          >
            {loading ? '⏳' : '📤'}
          </button>
        </form>
      </div>
    </div>
  )
}

export default App
