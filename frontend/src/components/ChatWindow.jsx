import React, { useEffect, useRef } from 'react'
import { MessageList } from './MessageList'
import { InputBox } from './InputBox'

export function ChatWindow ({ messages, isStreaming, onSend, sessions, onLoadSession, onListSessions }) {
  const bottomRef = useRef(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  return (
    <div className="chat-window">
      <div className="message-scroll">
        <MessageList messages={messages} />
        <div ref={bottomRef} />
      </div>
      <InputBox
        onSend={onSend}
        disabled={isStreaming}
        sessions={sessions}
        onLoadSession={onLoadSession}
        onListSessions={onListSessions}
      />
    </div>
  )
}
