#!/usr/bin/env bash
# 14M teacher -> 9,889-parameter student; foreground training with saved logs.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export STUDENT_SIZE=10k
exec bash "$SCRIPT_DIR/train_distill_1m.sh" "$@"
