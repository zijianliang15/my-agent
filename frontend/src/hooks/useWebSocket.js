import { useCallback, useEffect, useRef, useState } from 'react'

const WS_URL = 'ws://127.0.0.1:8765/ws'
const MAX_RECONNECT_DELAY = 5000

export function useWebSocket () {
  const wsRef = useRef(null)
  const reconnectTimerRef = useRef(null)
  const reconnectAttemptRef = useRef(0)
  const [connected, setConnected] = useState(false)
  const [messages, setMessages] = useState([])
  const [status, setStatus] = useState('Connecting...')
  const [permissionRequest, setPermissionRequest] = useState(null)
  const [sessions, setSessions] = useState([])
  const [isStreaming, setIsStreaming] = useState(false)
  const [autoApprove, setAutoApprove] = useState(false)
  const [statisticsEnabled, setStatisticsEnabled] = useState(false)
  const [currentSessionId, setCurrentSessionId] = useState(null)

  const connect = useCallback(() => {
    if (wsRef.current) {
      try { wsRef.current.close() } catch { /* ignore */ }
    }

    const ws = new WebSocket(WS_URL)
    wsRef.current = ws

    ws.onopen = () => {
      reconnectAttemptRef.current = 0
      setConnected(true)
      setStatus('Connected')
      ws.send(JSON.stringify({ type: 'list_sessions' }))
    }

    ws.onclose = () => {
      setConnected(false)
      setStatus('Disconnected – retrying...')
      wsRef.current = null
      // Exponential backoff reconnect
      const delay = Math.min(1000 * 2 ** reconnectAttemptRef.current, MAX_RECONNECT_DELAY)
      reconnectAttemptRef.current += 1
      reconnectTimerRef.current = setTimeout(connect, delay)
    }

    ws.onerror = () => {
      setStatus('Connection error – retrying...')
    }

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data)
        handleMessage(data)
      } catch {
        // ignore non-JSON
      }
    }
  }, [])

  useEffect(() => {
    connect()
    return () => {
      if (reconnectTimerRef.current) clearTimeout(reconnectTimerRef.current)
      if (wsRef.current) {
        try { wsRef.current.close() } catch { /* ignore */ }
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const handleMessage = useCallback((data) => {
    switch (data.type) {
      case 'stream': {
        setMessages((prev) => {
          const last = prev[prev.length - 1]
          if (last && last.role === 'assistant' && last.streaming) {
            const updated = [...prev]
            updated[updated.length - 1] = {
              ...last,
              content: last.content + data.content,
            }
            return updated
          }
          return [
            ...prev,
            { role: 'assistant', content: data.content, streaming: true, toolCalls: [] },
          ]
        })
        setIsStreaming(true)
        break
      }

      case 'tool_calls': {
        setMessages((prev) => {
          const last = prev[prev.length - 1]
          if (last && last.role === 'assistant' && last.streaming) {
            const updated = [...prev]
            updated[updated.length - 1] = {
              ...last,
              streaming: false,
              toolCalls: data.calls,
            }
            return updated
          }
          return prev
        })
        setIsStreaming(false)
        break
      }

      case 'tool_result': {
        setMessages((prev) => [
          ...prev,
          {
            role: 'tool',
            name: data.name,
            content: data.result,
          },
        ])
        break
      }

      case 'error': {
        setMessages((prev) => [
          ...prev,
          { role: 'system', content: `Error: ${data.message}`, isError: true },
        ])
        setIsStreaming(false)
        break
      }

      case 'info':
      case 'status': {
        setStatus(data.message)
        if (data.type === 'info') {
          setMessages((prev) => [...prev, { role: 'system', content: data.message }])
        }
        break
      }

      case 'assistant_done': {
        setMessages((prev) => {
          const last = prev[prev.length - 1]
          if (last && last.role === 'assistant') {
            const updated = [...prev]
            updated[updated.length - 1] = { ...last, duration: data.duration }
            return updated
          }
          return prev
        })
        break
      }

      case 'done': {
        setMessages((prev) => {
          const last = prev[prev.length - 1]
          if (last && last.role === 'assistant' && last.streaming) {
            const updated = [...prev]
            updated[updated.length - 1] = { ...last, streaming: false }
            return updated
          }
          return prev
        })
        setIsStreaming(false)
        wsRef.current?.send(JSON.stringify({ type: 'list_sessions' }))
        break
      }

      case 'permission_request': {
        setPermissionRequest(data)
        break
      }

      case 'sessions': {
        setSessions(data.sessions || [])
        break
      }

      case 'session_loaded': {
        console.log('[ws] session_loaded', data.session_id, 'messages count:', (data.messages || []).length)
        setMessages(data.messages || [])
        setCurrentSessionId(data.session_id || null)
        setIsStreaming(false)
        break
      }

      default:
        break
    }
  }, [])

  const sendMessage = useCallback((text) => {
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      setMessages((prev) => [
        ...prev,
        { role: 'system', content: 'Not connected to backend. Please make sure the Python server is running.', isError: true },
      ])
      return
    }
    setMessages((prev) => [...prev, { role: 'user', content: text }])
    wsRef.current.send(JSON.stringify({ type: 'send_message', text }))
    setIsStreaming(true)
  }, [])

  const respondPermission = useCallback((id, approved) => {
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) return
    wsRef.current.send(JSON.stringify({ type: 'permission_response', id, approved }))
    setPermissionRequest(null)
  }, [])

  const toggleAutoApprove = useCallback(() => {
    const next = !autoApprove
    setAutoApprove(next)
    wsRef.current?.send(JSON.stringify({ type: 'set_auto_approve', enabled: next }))
  }, [autoApprove])

  const toggleStatistics = useCallback(() => {
    const next = !statisticsEnabled
    setStatisticsEnabled(next)
    wsRef.current?.send(JSON.stringify({ type: 'toggle_statistics', enabled: next }))
  }, [statisticsEnabled])

  const loadSession = useCallback((sessionId) => {
    wsRef.current?.send(JSON.stringify({ type: 'load_session', session_id: sessionId }))
    setMessages([])
    setCurrentSessionId(sessionId)
  }, [])

  const newSession = useCallback(() => {
    wsRef.current?.send(JSON.stringify({ type: 'new_session' }))
    setMessages([])
    setCurrentSessionId(null)
  }, [])

  const listSessions = useCallback(() => {
    wsRef.current?.send(JSON.stringify({ type: 'list_sessions' }))
  }, [])

  const deleteSession = useCallback((sessionId) => {
    if (sessionId === currentSessionId) {
      setMessages([])
      setCurrentSessionId(null)
    }
    wsRef.current?.send(JSON.stringify({ type: 'delete_session', session_id: sessionId }))
  }, [currentSessionId])

  return {
    connected,
    status,
    messages,
    permissionRequest,
    sessions,
    isStreaming,
    autoApprove,
    currentSessionId,
    sendMessage,
    respondPermission,
    toggleAutoApprove,
    toggleStatistics,
    loadSession,
    newSession,
    listSessions,
    deleteSession,
  }
}
