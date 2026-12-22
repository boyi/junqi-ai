#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if [ -z "${VIRTUAL_ENV:-}" ] && [ -d .venv ]; then
    . .venv/bin/activate
fi
unset CONDA_PREFIX
if [ "$(uname -s)" = Darwin ]; then
    maturin develop --release --locked --skip-install -- -C link-arg=-Wl,-fixup_chains
else
    maturin develop --release --locked --skip-install
fi
python -c 'from junqi._engine import Game'
