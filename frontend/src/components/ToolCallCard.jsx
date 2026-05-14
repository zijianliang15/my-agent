import React, { useState } from 'react'

export function ToolCallCard ({ name, result }) {
  const [expanded, setExpanded] = useState(false)

  return (
    <div className="tool-call-card">
      <button
        className="tool-call-header"
        onClick={() => setExpanded(!expanded)}
      >
        <span className="tool-call-icon">✓</span>
        <span className="tool-call-name">{name} result</span>
        <span className="tool-call-chevron">{expanded ? '▾' : '▸'}</span>
      </button>
      {expanded && (
        <pre className="tool-call-body">{result}</pre>
      )}
    </div>
  )
}
