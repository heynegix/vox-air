#!/usr/bin/env bash
# Starts VOX Air. Installs it first when it is new or has been updated.
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
cmp -s setup/requirements.txt .venv/ready || bash setup/install.sh || exit 1
exec .venv/bin/python -m voxair "$@"
