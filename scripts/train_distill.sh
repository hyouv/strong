#!/usr/bin/env bash
# Boss-routed policy distillation on the stock HARD -> ABYSS recipe.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ROOT_DIR="${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
cd "${ROOT_DIR}"

STAGE="${1:-all}"
if (( $# > 0 )); then shift; fi
case "${STAGE}" in
  all|hard|abyss)
    if (( $# > 0 )); then echo "Usage: INIT_CKPT=<model.pt> RUN_ID=<name> $0 [all|hard|abyss]" >&2; exit 2; fi
    ;;
  eval_hard|eval_abyss)
    if (( $# > 1 )); then echo "Usage: RUN_ID=<name> $0 ${STAGE} [ckpt]" >&2; exit 2; fi
    ;;
  eval_boss17) ;;
  *) echo "Usage: INIT_CKPT=<model.pt> RUN_ID=<name> $0 [all|hard|abyss|eval_hard|eval_abyss|eval_boss17 [ckpt...]]" >&2; exit 2 ;;
esac

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_$$}"
if [[ ! "${RUN_ID}" =~ ^[a-zA-Z0-9_-]+$ ]]; then echo 'Invalid RUN_ID' >&2; exit 2; fi
DISTILL_RUN_ID="${RUN_ID}"
PREFIX="checkpoints/distill_${RUN_ID}"
export HARD_CKPT="${PREFIX}_hard_last.pt" HARD_BEST_CKPT="${PREFIX}_hard_best.pt"
export ABYSS_CKPT="${PREFIX}_abyss_last.pt" ABYSS_BEST_CKPT="${PREFIX}_abyss_best.pt"
export HARD_INIT_CKPT="${INIT_CKPT:-}"
export ABYSS_INIT_CKPT="${ABYSS_INIT_CKPT:-${HARD_BEST_CKPT}}"
export DISTILL_TEACHER_CKPT="${TEACHER_CKPT:-checkpoints/boss17_run01_abyss_best.pt}"
export DISTILL_TEACHER_BOSS="${DISTILL_TEACHER_BOSS:-boss_17}"
export DISTILL_COEF="${DISTILL_COEF:-1.0}"
export DISTILL_SELF_COEF="${DISTILL_SELF_COEF:--1}"
export LOG_FILE="logs/distill_${RUN_ID}_${STAGE}.log"

if [[ "${STAGE}" == all || "${STAGE}" == hard ]]; then
  if [[ -z "${HARD_INIT_CKPT}" || ! -f "${HARD_INIT_CKPT}" ]]; then
    echo "ERROR: set INIT_CKPT to an existing original-model checkpoint for ${STAGE}." >&2
    exit 1
  fi
fi
if [[ "${STAGE}" == all || "${STAGE}" == hard || "${STAGE}" == abyss ]]; then
  if [[ ! -f "${DISTILL_TEACHER_CKPT}" ]]; then
    echo "ERROR: teacher checkpoint not found: ${DISTILL_TEACHER_CKPT}" >&2
    exit 1
  fi
fi
if [[ "${STAGE}" == all || "${STAGE}" == hard ]]; then
  paths=("${HARD_CKPT}" "${HARD_BEST_CKPT}")
  if [[ "${STAGE}" == all ]]; then paths+=("${ABYSS_CKPT}" "${ABYSS_BEST_CKPT}"); fi
  for path in "${paths[@]}"; do
    if [[ -e "${path}" ]]; then
      echo "ERROR: ${path} exists; choose a new RUN_ID or continue with a later stage." >&2
      exit 1
    fi
  done
fi

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"; else PYTHON_BIN=python3; fi
fi
if [[ -z "${STRONGHOLD_NODE:-}" ]]; then
  for cand in "${ROOT_DIR}/.tools/node/bin/node" "${ROOT_DIR}/.tools/node/node"; do
    if [[ -x "${cand}" ]]; then export STRONGHOLD_NODE="${cand}"; break; fi
  done
fi
mkdir -p checkpoints logs

# RUN_ID in the general launcher loads unrelated v2feat_cold continuation files.
unset RUN_ID
printf 'Boss-routed distillation | run=%s | stage=%s | log=%s\n' "${DISTILL_RUN_ID}" "${STAGE}" "${LOG_FILE}"
run_stage() {
  bash "${SCRIPT_DIR}/train_v2.sh" "$@"
}

case "${STAGE}" in
  all)
    run_stage hard
    run_stage abyss
    ;;
  hard|abyss)
    run_stage "${STAGE}"
    ;;
  eval_hard|eval_abyss)
    if [[ "${STAGE}" == eval_hard ]]; then default_ckpt="${HARD_BEST_CKPT}"; else default_ckpt="${ABYSS_BEST_CKPT}"; fi
    run_stage "${STAGE}" "${1:-${default_ckpt}}"
    ;;
  eval_boss17)
    ckpts=("$@")
    if (( ${#ckpts[@]} == 0 )); then ckpts=("${ABYSS_BEST_CKPT}"); fi
    ckpt_args=()
    for ckpt in "${ckpts[@]}"; do
      if [[ ! -f "${ckpt}" ]]; then echo "ERROR: checkpoint not found: ${ckpt}" >&2; exit 1; fi
      ckpt_args+=(--ckpt "${ckpt}")
    done
    PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}" PYTHONUNBUFFERED=1 \
      "${PYTHON_BIN}" -u "${SCRIPT_DIR}/evaluate_by_boss.py" \
      --modes "${EVAL_MODES:-tier4}" --bosses "${EVAL_BOSSES:-boss_17}" \
      --episodes "${EVAL_EPISODES:-240}" --seed-start "${EVAL_SEED_START:-39000}" \
      --workers "${EVAL_WORKERS:-${PPO_WORKERS:-60}}" --device "${DEVICE:-cuda:0}" \
      "${ckpt_args[@]}" 2>&1 | tee -a "${LOG_FILE}"
    ;;
esac
