import React from 'react'
import { useWebSocket } from './hooks/useWebSocket'
import { SessionSidebar } from './components/SessionSidebar'
import { ChatWindow } from './components/ChatWindow'
import { PermissionDialog } from './components/PermissionDialog'

function App () {
  const {
    connected,
    status,
    messages,
    permissionRequest,
    sessions,
    isStreaming,
    autoApprove,
    statisticsEnabled,
    currentSessionId,
    sendMessage,
    respondPermission,
    toggleAutoApprove,
    toggleStatistics,
    loadSession,
    newSession,
    listSessions,
    deleteSession,
  } = useWebSocket()

  return (
    <div className="app">
      <SessionSidebar
        sessions={sessions}
        currentSessionId={currentSessionId}
        currentStatus={status}
        connected={connected}
        onLoadSession={loadSession}
        onNewSession={newSession}
        onRefresh={listSessions}
        onDeleteSession={deleteSession}
      />
      <main className="main">
        <header className="topbar">
          <h1>MyAgent</h1>
          <div className="topbar-controls">
            <span className={`status-dot ${connected ? 'online' : 'offline'}`} />
            <span className="status-text">{status}</span>
            <label className="auto-approve-toggle">
              <input
                type="checkbox"
                checked={autoApprove}
                onChange={toggleAutoApprove}
              />
              Auto-approve
            </label>
            <label className="auto-approve-toggle">
              <input
                type="checkbox"
                checked={statisticsEnabled}
                onChange={toggleStatistics}
              />
              Statistics
            </label>
          </div>
        </header>
        <ChatWindow
          messages={messages}
          isStreaming={isStreaming}
          onSend={sendMessage}
          sessions={sessions}
          onLoadSession={loadSession}
          onListSessions={listSessions}
        />
        {permissionRequest && (
          <PermissionDialog
            request={permissionRequest}
            onRespond={respondPermission}
          />
        )}
      </main>
    </div>
  )
}

export default App
