#!/usr/bin/env bash
# Foreground 14M -> 0.997M distillation; tee preserves a live console and log.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
cd "$ROOT_DIR"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
[[ "$RUN_ID" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid RUN_ID' >&2; exit 2; }
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
if [[ -z "${STRONGHOLD_NODE:-}" && -x "$ROOT_DIR/.tools/node/bin/node" ]]; then
  export STRONGHOLD_NODE="$ROOT_DIR/.tools/node/bin/node"
fi
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p logs
"$PYTHON_BIN" -u -m stronghold_rl.distill_small \
  --teacher "${TEACHER_CKPT:-checkpoints/distill_run02_abyss_best.pt}" \
  --out-dir "checkpoints/distill_1m_${RUN_ID}" \
  --device "${DEVICE:-cuda:0}" --workers "${WORKERS:-32}" \
  --updates "${UPDATES:-400}" --episodes-per-update "${EPISODES_PER_UPDATE:-120}" \
  --eval-every "${EVAL_EVERY:-10}" --eval-episodes "${EVAL_EPISODES:-400}" \
  "$@" 2>&1 | tee -a "logs/distill_1m_${RUN_ID}.log"
