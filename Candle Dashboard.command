#!/bin/zsh
# Open the local dashboard and keep it up to date while this terminal stays open.
set -eu
cd -- "${0:A:h}"
if [[ -x .venv/bin/candle ]]; then
  exec .venv/bin/candle dashboard --watch --open
fi
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
if command -v uv >/dev/null; then
  exec uv run candle dashboard --watch --open
fi
echo 'Candle needs its project environment or uv. See README.md for setup.' >&2
exit 1

