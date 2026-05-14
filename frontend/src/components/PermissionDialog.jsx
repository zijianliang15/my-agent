import React from 'react'

export function PermissionDialog ({ request, onRespond }) {
  const args = request.arguments || {}

  return (
    <div className="permission-overlay">
      <div className="permission-dialog">
        <h3>Approve Tool Call</h3>
        <div className="permission-tool-name">{request.tool_name}</div>
        <div className="permission-args">
          {Object.entries(args).map(([k, v]) => (
            <div key={k} className="permission-arg-row">
              <span className="permission-arg-key">{k}:</span>
              <span className="permission-arg-val">{String(v)}</span>
            </div>
          ))}
          {Object.keys(args).length === 0 && (
            <span className="dim">No arguments</span>
          )}
        </div>
        <div className="permission-actions">
          <button
            className="btn-deny"
            onClick={() => onRespond(request.id, false)}
          >
            Deny
          </button>
          <button
            className="btn-approve"
            onClick={() => onRespond(request.id, true)}
          >
            Approve
          </button>
        </div>
      </div>
    </div>
  )
}
