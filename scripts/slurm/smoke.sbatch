#!/usr/bin/env bash
#SBATCH --job-name=smoke
#SBATCH --partition=dg50
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.out

# 7-update distillation smoke test: proves the GPU path, the Node.js workers, the teacher routing and
# the distill[T rows=..% kl_T=.. kl_S=..] log line before committing ~9h of cluster time.
#
#   sbatch scripts/slurm/smoke.sbatch
#
# Submit from the repository root. Writes checkpoints/smoke_*.pt; delete them afterwards.

set -euo pipefail

# Slurm copies this script to /var/spool/slurmd/jobNNN/slurm_script, so BASH_SOURCE points at the spool
# copy, not the repository. Resolve the repo from the submit directory instead.
ROOT_DIR="${ROOT_DIR:-${SLURM_SUBMIT_DIR:-${PWD}}}"
[[ -f "${ROOT_DIR}/scripts/slurm/env.sh" ]] || ROOT_DIR="/data/home/dg002863/stronghold"
export ROOT_DIR
# shellcheck disable=SC1091
source "${ROOT_DIR}/scripts/slurm/env.sh"

INIT_CKPT="${INIT_CKPT:-checkpoints/v2feat_14m_bc01_abyss_ft200_best.pt}"
TEACHER_CKPT="${TEACHER_CKPT:-checkpoints/boss17_run01_abyss_best.pt}"
WORKERS="${PPO_WORKERS:-$(( SLURM_CPUS_PER_TASK - 4 ))}"

echo "=================================================================="
echo " smoke ${SLURM_JOB_ID:-?}  node=$(hostname)  gpus=${CUDA_VISIBLE_DEVICES:-<none>}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || true
echo "=================================================================="

rm -f checkpoints/smoke_last.pt checkpoints/smoke_best.pt

"${PYTHON_BIN}" -u -m stronghold_rl.ppo \
  --modes tier3 --eval-modes tier3 \
  --mix-modes 1-8 --mix-ratio-start 0.25 --mix-ratio-end 0.08 --mix-anneal-updates 60 \
  --init-ckpt "${INIT_CKPT}" \
  --teacher-ckpt "${TEACHER_CKPT}" --teacher-boss boss_17 \
  --distill-coef 1.0 --distill-self-coef -1 \
  --updates 7 --critic-warmup 2 \
  --episodes-per-update 24 --workers "${WORKERS}" --min-batch 8 \
  --minibatch-size 512 --ppo-epochs 2 \
  --kl-coef 0.025 --kl-coef-end 0.0 --kl-anneal-updates 80 \
  --round-discount --gamma-round 0.97 --gae-lambda-intra 0.95 --opening-mc-adv \
  --step-penalty -0.0005 --prep-timeout-penalty -0.25 --repeat-state-penalty -0.015 \
  --round-survive-bonus 0.04 --lp-loss-penalty -0.05 --lp-loss-mode fraction \
  --victory-reward 1.5 --defeat-reward -1.5 --hidden-clear-bonus 0.5 \
  --eval-episodes 0 --eval-every 0 \
  --amp-bf16 --device "${DEVICE}" \
  --out checkpoints/smoke_last.pt --best-out checkpoints/smoke_best.pt --save-every 100

echo "=== smoke finished; look for 'distill[T rows=' above ==="
ls -la checkpoints/smoke_last.pt 2>/dev/null || echo "WARNING: no checkpoint written"
