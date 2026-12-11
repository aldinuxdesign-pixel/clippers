#!/usr/bin/env bash
# Start the autoclip portal (macOS / Linux). First run installs the packages.
cd "$(dirname "$0")"
command -v ffmpeg >/dev/null || { echo "ffmpeg not found: install it first"; exit 1; }
if [ ! -f .venv/installed.ok ]; then
  echo "First-time setup, this takes a few minutes..."
  if [ ! -x .venv/bin/python ]; then
    # Some packages (onnxruntime for Whisper) lag behind the newest Python,
    # so prefer 3.12 / 3.11 / 3.13 / 3.10 over whatever python3 is.
    PY=""
    for c in python3.12 python3.11 python3.13 python3.10 python3; do
      if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(not (3,10) <= sys.version_info[:2] <= (3,13))' 2>/dev/null; then
        PY="$c"; break
      fi
    done
    if [ -z "$PY" ]; then
      echo "Python 3.10-3.13 not found. On a Mac: brew install python@3.12"; exit 1
    fi
    echo "Using $PY ($("$PY" --version))"
    "$PY" -m venv .venv || exit 1
  fi
  .venv/bin/python -m pip install -r requirements.txt || exit 1
  touch .venv/installed.ok
fi
exec .venv/bin/python -m portal "$@"
