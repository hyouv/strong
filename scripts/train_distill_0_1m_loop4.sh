#!/usr/bin/env bash
# 14M teacher -> 99,837-parameter 4-loop student (2L x 4 = 8 effective layers).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export STUDENT_SIZE=0.1m-loop4
exec bash "$SCRIPT_DIR/train_distill_1m.sh" --lr-warmup-updates "${LR_WARMUP_UPDATES:-10}" "$@"
