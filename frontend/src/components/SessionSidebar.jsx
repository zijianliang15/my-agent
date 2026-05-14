import React from 'react'

export function SessionSidebar ({ sessions, currentSessionId, currentStatus, connected, onLoadSession, onNewSession, onRefresh, onDeleteSession }) {
  return (
    <aside className="sidebar">
      <div className="sidebar-header">
        <h2>Sessions</h2>
        <button className="icon-btn" onClick={onNewSession} title="New session">
          +
        </button>
      </div>
      <div className="sidebar-list">
        {sessions.length === 0 && (
          <div className="sidebar-empty">No previous sessions</div>
        )}
        {sessions.map((s) => (
          <div
            key={s.session_id}
            className={`session-item ${s.session_id === currentSessionId ? 'active' : ''}`}
          >
            <button
              className="session-item-main"
              onClick={() => onLoadSession(s.session_id)}
            >
              <div className="session-desc">{s.description || '(no description)'}</div>
              <div className="session-meta">
                {s.message_count} msgs · {formatDate(s.last_active_at)}
              </div>
            </button>
            <button
              className="session-delete-btn"
              onClick={(e) => {
                e.stopPropagation()
                const desc = s.description || '(no description)'
                if (window.confirm(`Delete session "${desc}"?`)) {
                  onDeleteSession(s.session_id)
                }
              }}
              title="Delete session"
            >
              ×
            </button>
          </div>
        ))}
      </div>
      <div className="sidebar-footer">
        <button onClick={onRefresh} className="refresh-btn">Refresh</button>
        <div className="conn-status">
          <span className={`status-dot ${connected ? 'online' : 'offline'}`} />
          {connected ? 'Online' : 'Offline'}
        </div>
      </div>
    </aside>
  )
}

function formatDate (iso) {
  if (!iso) return ''
  try {
    const d = new Date(iso)
    return d.toLocaleString()
  } catch {
    return iso
  }
}
