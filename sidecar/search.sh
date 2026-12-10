#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/search"

if [[ ! -s .secret ]]; then
    (umask 077 && openssl rand -hex 32 >.secret)
fi
chmod 600 .secret

uv sync --frozen --quiet
export SEARXNG_SETTINGS_PATH="$PWD/settings.yml"
export SEARXNG_BIND_ADDRESS=127.0.0.1
export SEARXNG_PORT=8888
SEARXNG_SECRET="$(<.secret)"
export SEARXNG_SECRET
echo "search starting on http://127.0.0.1:8888 (Ctrl-C stops it)"
exec uv run --frozen python -m searx.webapp
