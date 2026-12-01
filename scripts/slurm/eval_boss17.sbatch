#!/usr/bin/env bash
#SBATCH --job-name=evalb17
#SBATCH --partition=dg50
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.out

# Per-boss greedy evaluation with identical seeds across checkpoints.
#
#   sbatch scripts/slurm/eval_boss17.sbatch                       # defaults: original, teacher, distilled abyss best
#   sbatch scripts/slurm/eval_boss17.sbatch ckptA.pt ckptB.pt     # explicit checkpoints
#   EVAL_BOSSES=all EVAL_EPISODES=120 sbatch scripts/slurm/eval_boss17.sbatch
#
# Submit from the repository root.

set -euo pipefail

# Slurm copies this script to /var/spool/slurmd/jobNNN/slurm_script, so BASH_SOURCE points at the spool
# copy, not the repository. Resolve the repo from the submit directory instead.
ROOT_DIR="${ROOT_DIR:-${SLURM_SUBMIT_DIR:-${PWD}}}"
[[ -f "${ROOT_DIR}/scripts/slurm/env.sh" ]] || ROOT_DIR="/data/home/dg002863/stronghold"
export ROOT_DIR
# shellcheck disable=SC1091
source "${ROOT_DIR}/scripts/slurm/env.sh"

export RUN_ID="${RUN_ID:-run01}"
export EVAL_WORKERS="${EVAL_WORKERS:-$(( SLURM_CPUS_PER_TASK - 4 ))}"

if (( $# > 0 )); then
  ckpts=("$@")
elif [[ -n "${CKPTS:-}" ]]; then
  read -r -a ckpts <<< "${CKPTS}"
else
  ckpts=(
    "checkpoints/v2feat_14m_bc01_abyss_ft200_best.pt"
    "checkpoints/boss17_run01_abyss_best.pt"
    "checkpoints/distill_${RUN_ID}_abyss_best.pt"
  )
fi

for c in "${ckpts[@]}"; do
  [[ -f "${c}" ]] || { echo "ERROR: checkpoint not found: ${c}" >&2; exit 1; }
done

echo "=================================================================="
echo " eval ${SLURM_JOB_ID:-?}  bosses=${EVAL_BOSSES:-boss_17}  modes=${EVAL_MODES:-tier4}"
echo " episodes=${EVAL_EPISODES:-240}  workers=${EVAL_WORKERS}"
printf ' ckpt: %s\n' "${ckpts[@]}"
echo "=================================================================="

bash "${ROOT_DIR}/scripts/train_distill.sh" eval_boss17 "${ckpts[@]}"
