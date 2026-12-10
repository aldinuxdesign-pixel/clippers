#!/usr/bin/env bash
# Start the autoclip portal (macOS / Linux). First run installs the packages.
cd "$(dirname "$0")"
command -v ffmpeg >/dev/null || { echo "ffmpeg not found: install it first"; exit 1; }
if [ ! -f .venv/installed.ok ]; then
  echo "First-time setup, this takes a few minutes..."
  [ -x .venv/bin/python ] || python3 -m venv .venv || exit 1
  .venv/bin/python -m pip install -r requirements.txt || exit 1
  touch .venv/installed.ok
fi
exec .venv/bin/python -m portal "$@"
