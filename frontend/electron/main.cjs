const { app, BrowserWindow, dialog } = require('electron')
const path = require('path')
const { spawn } = require('child_process')
const fs = require('fs')

let mainWindow = null
let backendProcess = null

const isDev = process.env.NODE_ENV === 'development' || !app.isPackaged

function findPython () {
  const projectRoot = path.join(__dirname, '../..')
  const candidates = [
    path.join(projectRoot, '.venv', 'bin', 'python'),
    path.join(projectRoot, '.venv', 'bin', 'python3'),
    path.join(projectRoot, 'venv', 'bin', 'python'),
    path.join(projectRoot, 'venv', 'bin', 'python3'),
    process.platform === 'win32' ? 'python' : 'python3',
  ]
  for (const c of candidates) {
    if (fs.existsSync(c)) return c
  }
  return candidates[candidates.length - 1]
}

function createWindow () {
  mainWindow = new BrowserWindow({
    width: 1400,
    height: 900,
    minWidth: 900,
    minHeight: 600,
    titleBarStyle: 'hiddenInset',
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  })

  if (isDev) {
    mainWindow.loadURL('http://localhost:5173')
    mainWindow.webContents.openDevTools()
  } else {
    mainWindow.loadFile(path.join(__dirname, '../dist/index.html'))
  }

  mainWindow.on('closed', () => {
    mainWindow = null
  })
}

function startBackend () {
  const pythonPath = findPython()
  const projectRoot = path.join(__dirname, '../..')

  console.log(`[Electron] Starting backend with: ${pythonPath}`)

  backendProcess = spawn(pythonPath, ['-m', 'src.api_server'], {
    cwd: projectRoot,
    env: { ...process.env, PYTHONPATH: projectRoot },
    stdio: 'pipe',
  })

  let started = false
  backendProcess.stdout.on('data', (data) => {
    const text = data.toString().trim()
    console.log(`[Backend] ${text}`)
    if (text.includes('Uvicorn running')) {
      started = true
    }
  })

  backendProcess.stderr.on('data', (data) => {
    const text = data.toString().trim()
    console.error(`[Backend] ${text}`)
    if (text.includes('Uvicorn running')) {
      started = true
    }
  })

  backendProcess.on('error', (err) => {
    console.error(`[Backend] Failed to start: ${err.message}`)
    if (mainWindow) {
      dialog.showErrorBox(
        'Backend Failed to Start',
        `Could not start Python backend:\n${err.message}\n\nMake sure Python dependencies are installed:\n  pip install -e .`
      )
    }
  })

  backendProcess.on('close', (code) => {
    console.log(`Backend exited with code ${code}`)
    if (code !== 0 && code !== null && mainWindow) {
      dialog.showErrorBox(
        'Backend Crashed',
        `Python backend exited with code ${code}.\n\nCheck the terminal for error details.`
      )
    }
  })

  return started
}

app.whenReady().then(() => {
  startBackend()
  // Give the backend a moment to start
  setTimeout(createWindow, 1500)

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow()
  })
})

app.on('window-all-closed', () => {
  if (backendProcess) {
    backendProcess.kill()
    backendProcess = null
  }
  if (process.platform !== 'darwin') app.quit()
})

app.on('before-quit', () => {
  if (backendProcess) {
    backendProcess.kill()
    backendProcess = null
  }
})
