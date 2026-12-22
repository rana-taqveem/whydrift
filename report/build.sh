#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if [ -x .venv/bin/python ]; then PY=.venv/bin/python
elif [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
else PY=python
fi
if [ "${1:-}" = figures ]; then set -- --refresh; fi
exec "$PY" report/build.py "$@"
