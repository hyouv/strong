#!/usr/bin/env bash
# 14M teacher -> 99,325-parameter student; keeps 1M runs in separate paths.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export STUDENT_SIZE=0.1m
exec bash "$SCRIPT_DIR/train_distill_1m.sh" "$@"
