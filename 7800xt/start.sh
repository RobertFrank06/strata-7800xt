#!/bin/bash
# Fills in the paths of qwen4-35b-a3b.json.in and starts the server.
#   MODELS=/path/to/models DATA=/path/to/strata-data HOST=127.0.0.1 7800xt/start.sh [--config-only] [server arguments, for example --port 8090]
set -euo pipefail
ENGINE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="${MODELS:-$(dirname "$(dirname "$ENGINE")")/models}"
DATA="${DATA:-$(dirname "$ENGINE")/Strata-data}"
HOST="${HOST:-127.0.0.1}"   # HOST=0.0.0.0 also answers other machines
OUT="$ENGINE/terminal/strata-qwen4-35b-a3b-ud-q4_k_xl.json"
sed -e "s|@ENGINE@|$ENGINE|g" -e "s|@MODELS@|$MODELS|g" -e "s|@DATA@|$DATA|g" -e "s|@HOME@|$HOME|g" -e "s|@HOST@|$HOST|g" "$ENGINE/7800xt/qwen4-35b-a3b.json.in" > "$OUT"
if [ "${1:-}" = "--config-only" ]; then echo "$OUT"; exit 0; fi
cd "$ENGINE/terminal"
exec .venv/bin/python serve/server.py --engine strata --config "$OUT" "$@"
