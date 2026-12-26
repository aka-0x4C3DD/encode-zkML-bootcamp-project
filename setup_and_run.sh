#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
LOG_FILE="setup_log_${TIMESTAMP}.txt"
: > "$LOG_FILE"

log() {
  local level="$1"
  local message="$2"
  local now
  now="$(date '+%Y-%m-%d %H:%M:%S')"
  printf '[%s] %s: %s\n' "$now" "$level" "$message" | tee -a "$LOG_FILE"
}

on_error() {
  local line="$1"
  local code="$2"
  log "ERROR" "Setup failed at line ${line} (exit code ${code}). Check ${LOG_FILE}."
}

trap 'on_error "$LINENO" "$?"' ERR

log "SYSTEM" "==================================================="
log "SYSTEM" "zkML Emotion Analysis Setup & Startup"
log "SYSTEM" "==================================================="

EXTRAS="${ZKML_SETUP_EXTRAS:-fhe,zkp}"
HOST="${ZKML_FLASK_HOST:-127.0.0.1}"
PORT="${ZKML_FLASK_PORT:-5000}"

if command -v uv >/dev/null 2>&1; then
  log "SYSTEM" "Syncing environment via uv..."
  uv sync --frozen --no-build --extra fhe --extra zkp 2>&1 | tee -a "$LOG_FILE"
  PYTHON_BIN=".venv/bin/python"
  GUNICORN_BIN=".venv/bin/gunicorn"
else
  if ! command -v python3 >/dev/null 2>&1; then
    log "ERROR" "Neither uv nor python3 is available on PATH."
    exit 1
  fi
  if [[ ! -d ".venv" ]]; then
    log "SYSTEM" "Creating virtual environment in .venv..."
    python3 -m venv .venv 2>&1 | tee -a "$LOG_FILE"
  fi
  PYTHON_BIN=".venv/bin/python"
  GUNICORN_BIN=".venv/bin/gunicorn"
  log "SYSTEM" "Installing hash-verified wheels [${EXTRAS}] via pip..."
  "$PYTHON_BIN" -m pip install --only-binary :all: --require-hashes -r requirements.txt 2>&1 | tee -a "$LOG_FILE"
  export PYTHONPATH="${SCRIPT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
fi

log "SYSTEM" "Ensuring distilled head ONNX artifact is exported..."
"$PYTHON_BIN" -m zkml_emotion.cli export-model 2>&1 | tee -a "$LOG_FILE"

if ! "$PYTHON_BIN" -m zkml_emotion.cli prepare-backend --check >/dev/null 2>&1; then
  log "SYSTEM" "Preparing active privacy backend..."
  "$PYTHON_BIN" -m zkml_emotion.cli prepare-backend 2>&1 | tee -a "$LOG_FILE"
else
  log "SYSTEM" "Privacy backend already prepared (manifest verified)."
fi

log "SUCCESS" "Setup complete. Starting Gunicorn bound to ${HOST}:${PORT}"
exec "$GUNICORN_BIN" --workers 1 --threads 4 --bind "${HOST}:${PORT}" "zkml_emotion.web:create_app()"
