import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const showcaseRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const backendRoot = path.join(showcaseRoot, 'backend')
const python = process.env.LAB_PYTHON
  ? path.resolve(process.env.LAB_PYTHON)
  : path.join(backendRoot, process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python')

if (!existsSync(python)) {
  console.error('Inference environment missing. Run `uv sync --project backend` from showcase/.')
  process.exit(1)
}

const api = spawn(python, ['-m', 'uvicorn', 'main:app', '--host', '127.0.0.1', '--port', '8000'], {
  cwd: backendRoot,
  stdio: 'inherit',
})
const web = spawn(process.execPath, [path.join(showcaseRoot, 'node_modules/vite/bin/vite.js'), '--host', '127.0.0.1'], {
  cwd: showcaseRoot,
  stdio: 'inherit',
})

const children = [api, web]
let shuttingDown = false

function stopChildren(signal = 'SIGTERM') {
  if (shuttingDown) return
  shuttingDown = true
  for (const child of children) {
    if (child.exitCode === null && child.signalCode === null) child.kill(signal)
  }
}

for (const child of children) {
  child.on('error', error => {
    console.error(`Could not start showcase process: ${error.message}`)
    process.exitCode = 1
    stopChildren()
  })
  child.on('exit', code => {
    if (!shuttingDown) {
      process.exitCode = code ?? 1
      stopChildren()
    }
  })
}

process.on('SIGINT', () => stopChildren('SIGINT'))
process.on('SIGTERM', () => stopChildren('SIGTERM'))
