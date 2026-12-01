#!/usr/bin/env bash
# Branch-specific BC -> normal -> hard -> abyss run; all solo boss pools contain only boss_17.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ROOT_DIR="${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
cd "${ROOT_DIR}"
# The boss_17-only solo pools live in simulator/engine/data/versions/act3autochess-v3_1/config.json at
# commit ea0cace. The distillation work restored the stock multi-boss pools, so refuse to run silently
# as an all-boss experiment: `git checkout ea0cace -- <that config.json>` re-enables this launcher.
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"; else PYTHON_BIN=python3; fi
fi
PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}" "${PYTHON_BIN}" -c "
from stronghold_rl.catalog import get_catalog
bad = [m for m, p in get_catalog().mode_boss_weights.items() if m.startswith('mode_single') and [b for b, _ in p] != ['boss_17']]
raise SystemExit(1 if bad else 0)
" || { echo 'ERROR: solo boss pools are not boss_17-only (see comment above); refusing to run.' >&2; exit 1; }
STAGE="${1:-all}"
case "${STAGE}" in
  all|bc|ppo|normal|hard|abyss|eval_normal|eval_hard|eval_abyss) ;;
  *) echo "Usage: RUN_ID=<name> $0 [all|bc|ppo|normal|hard|abyss|eval_normal|eval_hard|eval_abyss]" >&2; exit 2 ;;
esac
if (( $# > 1 )); then echo 'Use RUN_ID to select checkpoints; only one stage argument is accepted.' >&2; exit 2; fi
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_$$}"
if [[ ! "${RUN_ID}" =~ ^[a-zA-Z0-9_-]+$ ]]; then echo 'Invalid RUN_ID' >&2; exit 2; fi
export BOSS17_RUN_ID="${RUN_ID}"
PREFIX="checkpoints/boss17_${RUN_ID}"
export BC_DATASET_CACHE="data/boss17_${RUN_ID}_bc.pt"
export BC_CKPT="${PREFIX}_bc.pt"
export NORMAL_CKPT="${PREFIX}_normal_last.pt" NORMAL_BEST_CKPT="${PREFIX}_normal_best.pt"
export HARD_CKPT="${PREFIX}_hard_last.pt" HARD_BEST_CKPT="${PREFIX}_hard_best.pt"
export ABYSS_CKPT="${PREFIX}_abyss_last.pt" ABYSS_BEST_CKPT="${PREFIX}_abyss_best.pt"
export NORMAL_INIT_CKPT="${BC_CKPT}" HARD_INIT_CKPT="${NORMAL_BEST_CKPT}" ABYSS_INIT_CKPT="${HARD_BEST_CKPT}"
export ABYSS_BOSS_WEIGHTS='boss_17:1' ABYSS_EVAL_BOSS_WEIGHTS='boss_17:1'
export LOG_FILE="logs/boss17_${RUN_ID}_${STAGE}.log"
if [[ "${STAGE}" == all || "${STAGE}" == bc ]]; then
  for path in "${BC_DATASET_CACHE}" "${BC_CKPT}" "${NORMAL_CKPT}" "${NORMAL_BEST_CKPT}" \
    "${HARD_CKPT}" "${HARD_BEST_CKPT}" "${ABYSS_CKPT}" "${ABYSS_BEST_CKPT}"; do
    if [[ -e "${path}" ]]; then
      echo "ERROR: ${path} exists; choose a new RUN_ID or continue with a later stage." >&2
      exit 1
    fi
  done
fi
# RUN_ID in the general launcher loads old v2feat_cold continuation files.
# This experiment always uses the explicit stage handoffs above.
unset RUN_ID
printf 'Boss17-only | run=%s | stage=%s | log=%s\n' "${BOSS17_RUN_ID}" "${STAGE}" "${LOG_FILE}"
exec bash "${SCRIPT_DIR}/train_v2.sh" "${STAGE}"
