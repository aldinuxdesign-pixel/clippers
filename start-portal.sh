#!/usr/bin/env bash
# Start the autoclip portal (macOS / Linux). First run installs the packages.
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt || exit 1
fi
.venv/bin/python -m portal "$@"
