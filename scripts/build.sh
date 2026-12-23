#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if [ -z "${VIRTUAL_ENV:-}" ] && [ -d .venv ]; then
    . .venv/bin/activate
fi
unset CONDA_PREFIX
if [ "$(uname -s)" = Darwin ]; then
    maturin develop --release --locked --skip-install -- -C link-arg=-Wl,-fixup_chains
    if ! error=$(python -c 'from junqi._engine import Game' 2>&1); then
        case "$error" in
            *"mis-aligned LINKEDIT string pool"*)
                echo "Retrying with the classic Apple linker after a LINKEDIT alignment error" >&2
                maturin develop --release --locked --skip-install -- -C link-arg=-Wl,-ld_classic
                ;;
            *) printf '%s\n' "$error" >&2; exit 1 ;;
        esac
    fi
else
    maturin develop --release --locked --skip-install
fi
python -c 'from junqi._engine import Game'
