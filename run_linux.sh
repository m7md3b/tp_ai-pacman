#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if command -v python3 >/dev/null 2>&1; then
    exec python3 pacman_sim.py "$@"
elif command -v python >/dev/null 2>&1; then
    exec python pacman_sim.py "$@"
else
    echo "[ERROR] Python 3 is required. Install python3 via your package manager." >&2
    exit 1
fi
