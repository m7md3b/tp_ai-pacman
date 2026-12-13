#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if command -v python3 >/dev/null 2>&1; then
    exec python3 web_lab.py "$@"
elif command -v python >/dev/null 2>&1; then
    exec python web_lab.py "$@"
else
    echo "[ERROR] Python 3 not found. Please install python3." >&2
    exit 1
fi
