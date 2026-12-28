#!/usr/bin/env bash
cd "$(dirname "${BASH_SOURCE[0]}")"
[ -x .venv/bin/python ] || { echo "先に ./install.sh を実行してください。"; exit 1; }
exec .venv/bin/python -m voxair "$@"
