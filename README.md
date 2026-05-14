# MyAgent

A Python CLI agent inspired by [Claude Code](https://github.com/FantasticEggRoll/claude-code) architecture. Now with a **React + Electron** desktop frontend.

## Architecture

```
src/
├── main.py              # CLI entrypoint (Click) + REPL
├── api_server.py        # FastAPI WebSocket server for the desktop UI
├── ws_ui.py             # WebSocket UI adapter
├── ws_permissions.py    # WebSocket permission manager
├── config.py            # LLM client factory (multi-provider)
├── query_engine.py      # Core loop: stream → tool-call → execute → repeat
├── context.py           # System prompt with environment info
├── permissions.py       # Permission system (ASK / AUTO modes)
├── llm/
│   ├── base.py          # Abstract LLMClient interface
│   ├── openai_client.py # OpenAI-compatible APIs (OpenAI, DeepSeek, Qwen...)
│   └── anthropic_client.py # Anthropic Claude API
├── tools/
│   ├── base.py          # Tool base class + registry
│   ├── bash.py          # BashTool
│   ├── file_read.py     # FileReadTool
│   ├── file_write.py    # FileWriteTool
│   ├── file_edit.py     # FileEditTool (string replace)
│   └── grep.py          # GrepTool (rg/grep)
└── ui/
    ├── console.py       # Rich terminal UI (legacy CLI)
    └── ws_ui.py         # WebSocket UI (desktop frontend)

frontend/                  # Electron + React desktop app
├── electron/
│   ├── main.cjs         # Electron main process
│   └── preload.cjs      # Preload script
├── src/
│   ├── App.jsx
│   ├── components/
│   │   ├── ChatWindow.jsx
│   │   ├── MessageList.jsx
│   │   ├── InputBox.jsx
│   │   ├── ToolCallCard.jsx
│   │   ├── PermissionDialog.jsx
│   │   └── SessionSidebar.jsx
│   └── hooks/
│       └── useWebSocket.js
└── package.json
```

## Setup

### Python backend

```bash
# Create virtualenv and install dependencies
uv venv
uv pip install -e .
```

### Desktop frontend

```bash
cd frontend
npm install
```

> **Note:** `electron` and `electron-builder` are listed as optional dependencies. If your network environment cannot download the Electron binary, the frontend can still run in a browser via `npm run dev` (see below).

## Usage

### Desktop app (Electron)

```bash
# Install electron if optional deps were skipped
npm install electron electron-builder --save-dev

# Run in development mode
npm run electron:dev
```

### Browser mode (fallback)

If Electron cannot be installed, you can run the frontend in a browser and start the Python backend manually:

**Terminal 1 – start the backend:**
```bash
export AGENT_PROVIDER=openai
export AGENT_MODEL=gpt-4o
export AGENT_API_KEY=sk-...
PYTHONPATH=src python -m src.api_server
```

**Terminal 2 – start the frontend dev server:**
```bash
cd frontend
npm run dev
```

Then open `http://localhost:5173` in your browser.

### Legacy CLI

The original terminal UI is still available:

```bash
# OpenAI / DeepSeek / compatible
export AGENT_PROVIDER=openai
export AGENT_MODEL=gpt-4o
export AGENT_API_KEY=sk-...

# Or Anthropic
export AGENT_PROVIDER=anthropic
export AGENT_MODEL=claude-3-5-sonnet-20241022
export AGENT_API_KEY=sk-ant-...

# Run REPL
python -m src.main

# Or one-shot prompt
python -m src.main "List files in current directory"

# Auto-approve safe tools
python -m src.main --auto
```

## Features (Desktop UI)

- **Real-time streaming** – See LLM responses as they are generated
- **Tool call cards** – Expandable panels for tool inputs and results
- **Permission dialogs** – Approve or deny each tool call with one click
- **Auto-approve toggle** – Switch between ASK and AUTO modes from the top bar
- **Session sidebar** – Browse, load, and create conversation sessions
- **Slash commands** – `/compact`, `/history`, `/resume` work in the chat input

## Tools (MVP)

| Tool | Description |
|------|-------------|
| `bash` | Execute shell commands |
| `file_read` | Read file contents (text) |
| `file_write` | Create or overwrite files |
| `file_edit` | Partial file edit by string replacement |
| `grep` | Search code with ripgrep or grep |

## Testing

```bash
python -m pytest tests/ -v
```
