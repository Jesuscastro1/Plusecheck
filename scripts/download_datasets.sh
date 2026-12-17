#!/usr/bin/env sh
set -eu
# Metadata only by default. --download needs an explicitly approved byte budget.
uv run pulsecheck-download "$@"
