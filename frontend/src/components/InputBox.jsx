import React, { useState, useRef, useEffect, useCallback, useMemo } from 'react'

const SLASH_COMMANDS = [
  { name: 'compact', description: 'Trigger context compression manually (Layer 1–3)' },
  { name: 'debug-memory', description: 'Dump the full messages array for debugging' },
  { name: 'export', description: 'Export current session messages to a file (--path optional)' },
  { name: 'history', description: 'Show recent conversation history (last 50 rounds)' },
  { name: 'import', description: 'Import messages from a file (--path required)' },
  { name: 'resume', description: 'List recent sessions and resume one' },
  { name: 'help', description: 'Show available slash commands' },
]

const MAX_VISIBLE_SESSIONS = 5

function formatSessionTime (iso) {
  if (!iso) return ''
  try {
    const d = new Date(iso)
    return d.toLocaleString()
  } catch {
    return iso
  }
}

export function InputBox ({ onSend, disabled, sessions, onLoadSession, onListSessions }) {
  const [text, setText] = useState('')
  const [showPopup, setShowPopup] = useState(false)
  const [showResumePopup, setShowResumePopup] = useState(false)
  const [highlighted, setHighlighted] = useState(0)
  const textareaRef = useRef(null)
  const popupRef = useRef(null)
  const resumePopupRef = useRef(null)

  // Input history for up/down arrow navigation (not persisted)
  const [inputHistory, setInputHistory] = useState([])
  const [historyIndex, setHistoryIndex] = useState(-1)
  const [draftText, setDraftText] = useState('')

  const query = text.startsWith('/') && !text.includes(' ') ? text.slice(1) : ''
  const filteredCommands = query === ''
    ? SLASH_COMMANDS
    : SLASH_COMMANDS.filter(c => c.name.includes(query))

  const isResumeMode = text.trim() === '/resume'

  // Prepare sessions: reverse so newest is at bottom, limit to 50
  const displaySessions = useMemo(() => {
    const list = (sessions || []).slice(0, 50)
    return [...list].reverse()
  }, [sessions])

  useEffect(() => {
    if (isResumeMode) {
      setShowResumePopup(true)
      setShowPopup(false)
      if ((sessions || []).length === 0) {
        onListSessions?.()
      }
    } else if (text.startsWith('/') && !text.includes(' ')) {
      setShowResumePopup(false)
      setShowPopup(filteredCommands.length > 0)
    } else {
      setShowResumePopup(false)
      setShowPopup(false)
    }
  }, [text, isResumeMode, filteredCommands.length, sessions, onListSessions])

  useEffect(() => {
    setHighlighted(0)
  }, [query, showResumePopup])

  useEffect(() => {
    if (!disabled) {
      textareaRef.current?.focus()
    }
  }, [disabled])

  // Auto-scroll resume popup to bottom so newest sessions are visible
  useEffect(() => {
    if (showResumePopup && resumePopupRef.current) {
      const el = resumePopupRef.current
      el.scrollTop = el.scrollHeight
    }
  }, [showResumePopup, displaySessions.length])

  const insertCommand = useCallback((name) => {
    if (name === 'resume') {
      setText('/resume')
      // resume popup will show automatically due to useEffect above
    } else {
      setText(`/${name} `)
      setShowPopup(false)
      textareaRef.current?.focus()
    }
  }, [])

  const handleKeyDown = (e) => {
    // Up/Down arrow for input history when not in any popup
    if (!showPopup && !showResumePopup && inputHistory.length > 0) {
      if (e.key === 'ArrowUp') {
        e.preventDefault()
        if (historyIndex === -1) {
          setDraftText(text)
          const newIndex = inputHistory.length - 1
          setHistoryIndex(newIndex)
          setText(inputHistory[newIndex])
        } else if (historyIndex > 0) {
          const newIndex = historyIndex - 1
          setHistoryIndex(newIndex)
          setText(inputHistory[newIndex])
        }
        return
      }
      if (e.key === 'ArrowDown') {
        e.preventDefault()
        if (historyIndex === -1) {
          return
        }
        if (historyIndex < inputHistory.length - 1) {
          const newIndex = historyIndex + 1
          setHistoryIndex(newIndex)
          setText(inputHistory[newIndex])
        } else {
          setHistoryIndex(-1)
          setText(draftText)
        }
        return
      }
    }

    if (showResumePopup && displaySessions.length > 0) {
      if (e.key === 'ArrowDown') {
        e.preventDefault()
        setHighlighted(i => (i + 1) % displaySessions.length)
        scrollResumeToHighlighted((highlighted + 1) % displaySessions.length)
        return
      }
      if (e.key === 'ArrowUp') {
        e.preventDefault()
        setHighlighted(i => (i - 1 + displaySessions.length) % displaySessions.length)
        scrollResumeToHighlighted((highlighted - 1 + displaySessions.length) % displaySessions.length)
        return
      }
      if (e.key === 'Enter') {
        e.preventDefault()
        const s = displaySessions[highlighted]
        if (s) {
          onLoadSession?.(s.session_id)
          setText('')
          setShowResumePopup(false)
        }
        return
      }
      if (e.key === 'Escape') {
        setShowResumePopup(false)
        return
      }
    }

    if (showPopup && filteredCommands.length > 0) {
      if (e.key === 'ArrowDown') {
        e.preventDefault()
        setHighlighted(i => (i + 1) % filteredCommands.length)
        return
      }
      if (e.key === 'ArrowUp') {
        e.preventDefault()
        setHighlighted(i => (i - 1 + filteredCommands.length) % filteredCommands.length)
        return
      }
      if (e.key === 'Enter') {
        e.preventDefault()
        insertCommand(filteredCommands[highlighted].name)
        return
      }
      if (e.key === 'Escape') {
        setShowPopup(false)
        return
      }
    }

    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      submit()
    }
  }

  const scrollResumeToHighlighted = (idx) => {
    const container = resumePopupRef.current
    if (!container) return
    const items = container.querySelectorAll('.resume-popup-item')
    const item = items[idx]
    if (!item) return
    const containerRect = container.getBoundingClientRect()
    const itemRect = item.getBoundingClientRect()
    if (itemRect.top < containerRect.top) {
      container.scrollTop -= (containerRect.top - itemRect.top)
    } else if (itemRect.bottom > containerRect.bottom) {
      container.scrollTop += (itemRect.bottom - containerRect.bottom)
    }
  }

  const submit = () => {
    const trimmed = text.trim()
    if (!trimmed || disabled) return
    onSend(trimmed)
    // Save to input history (avoid duplicates at the end)
    setInputHistory(prev => {
      if (prev.length > 0 && prev[prev.length - 1] === trimmed) {
        return prev
      }
      return [...prev, trimmed]
    })
    setHistoryIndex(-1)
    setDraftText('')
    setText('')
    setShowPopup(false)
    setShowResumePopup(false)
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
    }
  }

  const autoResize = () => {
    const el = textareaRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = Math.min(el.scrollHeight, 200) + 'px'
  }

  return (
    <div className="input-box">
      {showPopup && (
        <div className="slash-popup" ref={popupRef}>
          <div className="slash-popup-header">Commands</div>
          {filteredCommands.map((cmd, idx) => (
            <div
              key={cmd.name}
              className={`slash-popup-item ${idx === highlighted ? 'active' : ''}`}
              onClick={() => insertCommand(cmd.name)}
              onMouseEnter={() => setHighlighted(idx)}
            >
              <span className="slash-popup-name">/{cmd.name}</span>
              <span className="slash-popup-desc">{cmd.description}</span>
            </div>
          ))}
        </div>
      )}

      {showResumePopup && (
        <div className="resume-popup" ref={resumePopupRef}>
          <div className="resume-popup-header">
            Select a session to resume
            <span className="resume-popup-count">{displaySessions.length} / 50</span>
          </div>
          {displaySessions.length === 0 && (
            <div className="resume-popup-empty">No previous sessions</div>
          )}
          {displaySessions.map((s, idx) => (
            <div
              key={s.session_id}
              className={`resume-popup-item ${idx === highlighted ? 'active' : ''}`}
              onClick={() => {
                onLoadSession?.(s.session_id)
                setText('')
                setShowResumePopup(false)
              }}
              onMouseEnter={() => setHighlighted(idx)}
            >
              <div className="resume-popup-desc">{s.description || '(no description)'}</div>
              <div className="resume-popup-meta">
                {s.message_count} msgs · {formatSessionTime(s.last_active_at)}
              </div>
            </div>
          ))}
        </div>
      )}

      <textarea
        ref={textareaRef}
        value={text}
        onChange={(e) => { setText(e.target.value); autoResize() }}
        onKeyDown={handleKeyDown}
        placeholder={disabled ? 'Waiting for response...' : 'Type a message...'}
        disabled={disabled}
        rows={1}
      />
      <button onClick={submit} disabled={disabled || !text.trim()}>
        {disabled ? (
          <span className="spinner" />
        ) : (
          'Send'
        )}
      </button>
    </div>
  )
}
