#!/usr/bin/env bash
#SBATCH --job-name=distill
#SBATCH --partition=dg50
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=100G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.out

# Boss-routed distillation on Slurm. Mirrors scripts/train_distill.sh, which stays the source of truth
# for the recipe; this wrapper only adapts it to a batch allocation.
#
#   sbatch scripts/slurm/distill.sbatch                       # full pipeline (hard -> abyss)
#   STAGE=hard sbatch --job-name=distill-hard --time=08:00:00 scripts/slurm/distill.sbatch
#   STAGE=abyss sbatch --job-name=distill-abyss --time=16:00:00 \
#       --dependency=afterok:<hard_jobid> scripts/slurm/distill.sbatch
#
# Submit from the repository root (the --output path is relative to the submit directory).

set -euo pipefail

# Slurm copies this script to /var/spool/slurmd/jobNNN/slurm_script, so BASH_SOURCE points at the spool
# copy, not the repository. Resolve the repo from the submit directory instead.
ROOT_DIR="${ROOT_DIR:-${SLURM_SUBMIT_DIR:-${PWD}}}"
[[ -f "${ROOT_DIR}/scripts/slurm/env.sh" ]] || ROOT_DIR="/data/home/dg002863/stronghold"
export ROOT_DIR
# shellcheck disable=SC1091
source "${ROOT_DIR}/scripts/slurm/env.sh"

STAGE="${STAGE:-all}"
export RUN_ID="${RUN_ID:-run01}"
export INIT_CKPT="${INIT_CKPT:-checkpoints/v2feat_14m_bc01_abyss_ft200_best.pt}"
export TEACHER_CKPT="${TEACHER_CKPT:-checkpoints/boss17_run01_abyss_best.pt}"

# The launcher spawns PPO_WORKERS Node.js simulator processes; never exceed the CPU allocation.
export PPO_WORKERS="${PPO_WORKERS:-$(( SLURM_CPUS_PER_TASK - 4 ))}"

echo "=================================================================="
echo " job ${SLURM_JOB_ID:-?}  node=$(hostname)  started=$(date -Is)"
echo " stage=${STAGE}  run_id=${RUN_ID}  workers=${PPO_WORKERS}  cpus=${SLURM_CPUS_PER_TASK:-?}"
echo " gpus=${CUDA_VISIBLE_DEVICES:-<none>}  device=${DEVICE}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || true
echo " node=$("${STRONGHOLD_NODE}" -v 2>/dev/null || echo '<missing>')  python=$("${PYTHON_BIN}" -V 2>&1)"
echo "=================================================================="

if [[ ! -f "${INIT_CKPT}" && ( "${STAGE}" == "all" || "${STAGE}" == "hard" ) ]]; then
  echo "ERROR: init checkpoint not found: ${INIT_CKPT}" >&2
  echo "Copy it to checkpoints/ or pass INIT_CKPT=/path/to/model.pt" >&2
  exit 1
fi
if [[ ! -f "${TEACHER_CKPT}" ]]; then
  echo "ERROR: teacher checkpoint not found: ${TEACHER_CKPT}" >&2
  exit 1
fi

bash "${ROOT_DIR}/scripts/train_distill.sh" "${STAGE}"
