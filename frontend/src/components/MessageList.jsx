import React from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { ToolCallCard } from './ToolCallCard'

export function MessageList ({ messages }) {
  if (messages.length === 0) {
    return (
      <div className="empty-state">
        <h2>Welcome to MyAgent</h2>
        <p>Type a message below to start working with your AI assistant.</p>
        <div className="shortcut-hints">
          <span><kbd>/compact</kbd> compress context</span>
          <span><kbd>/debug-memory</kbd> dump messages</span>
          <span><kbd>/history</kbd> view history</span>
          <span><kbd>/resume</kbd> resume session</span>
        </div>
      </div>
    )
  }

  // No workspace memory system messages to filter (task plan is now user role)
  const visibleMessages = messages

  return (
    <div className="message-list">
      {visibleMessages.map((msg, idx) => (
        <MessageItem key={idx} msg={msg} />
      ))}
    </div>
  )
}

function MessageItem ({ msg }) {
  if (msg.role === 'user') {
    return (
      <div className="message user-message">
        <div className="message-bubble">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.content}</ReactMarkdown>
        </div>
      </div>
    )
  }

  if (msg.role === 'tool') {
    return (
      <div className="message tool-message">
        <ToolCallCard name={msg.name} result={msg.content} />
      </div>
    )
  }

  if (msg.role === 'system') {
    return (
      <div className={`message system-message ${msg.isError ? 'error' : ''}`}>
        <div className="system-bubble" style={{ whiteSpace: 'pre-wrap' }}>{msg.content}</div>
      </div>
    )
  }

  // assistant
  return (
    <div className="message assistant-message">
      <div className="avatar">AI</div>
      <div className="message-body">
        <div className="message-bubble">
          {msg.content ? (
            <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.content}</ReactMarkdown>
          ) : msg.streaming ? (
            <span className="thinking">Thinking...</span>
          ) : (
            <span className="thinking">No text response</span>
          )}
          {msg.streaming && <span className="cursor" />}
        </div>
        {msg.duration !== undefined && (
          <div className="duration-badge">{msg.duration}ms</div>
        )}
        {msg.toolCalls && msg.toolCalls.length > 0 && (
          <div className="tool-calls-row">
            {msg.toolCalls.map((tc) => (
              <div key={tc.id} className="tool-call-badge">
                ▶ {tc.name}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
