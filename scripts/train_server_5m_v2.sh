#!/usr/bin/env bash
# Compatibility entry point; use train_v2.sh for new runs.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/train_v2.sh" "$@"
