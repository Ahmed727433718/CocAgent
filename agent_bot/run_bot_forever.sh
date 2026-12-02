#!/usr/bin/env bash
# Auto-Restart Watchdog for SHAM AGENT Telegram Bot on Google Colab Pro / Linux / Termux.
# Prevents silent disconnects, network timeouts, and duplicate 409 Conflict processes.

set -u
cd "$(dirname "$0")"

if [ -z "${TELEGRAM_BOT_TOKEN:-}" ]; then
  echo "ERROR: TELEGRAM_BOT_TOKEN is not set!"
  exit 1
fi

echo "[Watchdog] Starting TH19 Tactical Bot v2.0 with auto-restart..."
while true; do
  python3 bot/telegram_bot.py
  EXIT_CODE=$?
  echo "[Watchdog] Bot exited with code ${EXIT_CODE} at $(date). Restarting in 5s..."
  sleep 5
done
