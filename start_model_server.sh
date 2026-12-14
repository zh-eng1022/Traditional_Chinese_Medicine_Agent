#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -f "$PROJECT_DIR/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$PROJECT_DIR/.env"
    set +a
fi

MODEL_PORT="${LOCAL_MODEL_PORT:-8001}"

cd "$PROJECT_DIR/LLaVA-NeXT-main"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

exec uvicorn local_api:app --host 127.0.0.1 --port "$MODEL_PORT"
