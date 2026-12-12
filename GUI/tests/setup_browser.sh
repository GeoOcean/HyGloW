#!/usr/bin/env bash
# Playwright + headless Chromium for browser_check.py, in GUI/tests/.browser/ (git-ignored).
# The cluster has no browser and no sudo: Chromium's missing system libraries
# are copied from the conda installation instead.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="$HERE/.browser"
CONDA="${CONDA_ROOT:-$HOME/miniforge3}"
PYTHON="${PYTHON:-$CONDA/envs/bluemath-312/bin/python}"

mkdir -p "$DEST/libs"
[ -x "$DEST/venv/bin/python" ] || "$PYTHON" -m venv "$DEST/venv"
"$DEST/venv/bin/pip" install -q playwright

for lib in libatomic.so.1 libgbm.so.1 libdrm.so.2 libexpat.so.1 libffi.so.8 libwayland-server.so.0; do
    [ -e "$DEST/libs/$lib" ] && continue
    src=$(find "$CONDA" -name "$lib*" -type f 2>/dev/null | head -1)
    [ -n "$src" ] && cp -L "$src" "$DEST/libs/$lib" || echo "warning: $lib not found under $CONDA"
done

export LD_LIBRARY_PATH="$DEST/libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PLAYWRIGHT_BROWSERS_PATH="$DEST/browsers"
"$DEST/venv/bin/playwright" install chromium
missing=$(ldd "$DEST"/browsers/chromium_headless_shell-*/chrome-*/chrome-headless-shell | grep 'not found' || true)
[ -z "$missing" ] && echo "ready: $DEST" || { echo "still missing:"; echo "$missing"; exit 1; }
