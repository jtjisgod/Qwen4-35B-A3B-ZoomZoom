#!/usr/bin/env bash
# Supervisor for the Qwen4 Hibana fast server.
# With HIBANA_EXIT_ON_FAILURE=1 the process ends when the engine fails (CUDA error),
# so this loop restarts it; a /health 503 while the process is alive also forces a restart.
set -u
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
LOG="$HOME/qwen4-watch.log"

while true; do
  echo "[$(date '+%F %T')] starting hibana (start.sh)" >> "$LOG"
  ./start.sh >> "$LOG" 2>&1
  PID=$(cat "$HOME/.cache/qwen4-hibana/hibana.pid" 2>/dev/null || true)
  if [ -z "${PID:-}" ]; then
    echo "[$(date '+%F %T')] start.sh returned without a pid; retrying in 10s" >> "$LOG"
    sleep 10
    continue
  fi
  bad=0
  while kill -0 "$PID" 2>/dev/null; do
    if curl -sf --max-time 3 http://127.0.0.1:8888/health >/dev/null 2>&1; then
      bad=0
    else
      bad=$((bad + 1))
      if [ "$bad" -ge 18 ]; then
        echo "[$(date '+%F %T')] health failing for 90s (pid $PID); killing" >> "$LOG"
        kill "$PID" 2>/dev/null
        sleep 5
        kill -9 "$PID" 2>/dev/null
        break
      fi
    fi
    sleep 5
  done
  echo "[$(date '+%F %T')] hibana exited (pid $PID); restarting in 2s" >> "$LOG"
  rm -f "$HOME/.cache/qwen4-hibana/hibana.pid"
  sleep 2
done
