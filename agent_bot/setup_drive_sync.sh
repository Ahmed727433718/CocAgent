#!/usr/bin/env bash
# Permanent Google Drive Sync for SHAM AGENT on Google Colab Pro.
# Links pro_replays/, checkpoints/, and data/ directly to MyDrive/CocAgent_Memory
# so replays, trained models, and custom user armies survive 100% of Colab runtime resets!

set -e
DRIVE_ROOT="/content/drive/MyDrive/CocAgent_Memory"
BOT_DIR="/content/CocAgent/agent_bot"

if [ ! -d "/content/drive/MyDrive" ]; then
  echo "ERROR: Mount Google Drive first in a Colab cell: from google.colab import drive; drive.mount('/content/drive')"
  exit 1
fi

mkdir -p "$DRIVE_ROOT/pro_replays" "$DRIVE_ROOT/checkpoints" "$DRIVE_ROOT/data"
cd "$BOT_DIR"

for folder in pro_replays checkpoints data; do
  if [ -d "$folder" ] && [ ! -L "$folder" ]; then
    cp -rn "$folder/." "$DRIVE_ROOT/$folder/" 2>/dev/null || true
    rm -rf "$folder"
  fi
  ln -sfn "$DRIVE_ROOT/$folder" "$folder"
done

echo "✅ Permanent Google Drive Sync ACTIVE -> $DRIVE_ROOT"
ls -la "$BOT_DIR" | grep -E "pro_replays|checkpoints|data"
