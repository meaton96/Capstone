#!/usr/bin/env bash
# base-gp: freeze the live env/ into results/base-gp/code/env (+ STAMP), so a GP run that lasts hours never picks up
# edits other sessions make to env/ (memory "live-checkout runs pick up edits"). cells.py puts code/env first on
# sys.path and refuses to run from the live env/ unless --live is given.
# Usage (from anywhere): bash results/base-gp/make_snapshot.sh   (refuses to overwrite an existing snapshot)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
DEST="$HERE/code"
if [ -e "$DEST/env" ]; then
    echo "snapshot exists: $DEST/env (remove it first to re-freeze)" >&2
    exit 1
fi
mkdir -p "$DEST"
rsync -a --exclude '__pycache__' --exclude 'results/' --exclude 'tests/' --exclude '*.egg-info' \
    "$REPO/env/" "$DEST/env/"
{
    echo "snapshot $(date -Iseconds)"
    echo "git_head $(git -C "$REPO" rev-parse --short=8 HEAD)"
    echo "diff_sha $(git -C "$REPO" diff HEAD -- env | sha256sum | cut -c1-12)"
    echo "source env/ of the main checkout, minus results/, tests/, egg-info, __pycache__"
} > "$DEST/STAMP"
cat "$DEST/STAMP"
