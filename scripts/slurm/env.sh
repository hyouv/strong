#!/usr/bin/env bash
# Shared environment for Slurm jobs on the dg50 cluster (Rocky 8.10 + environment modules).
# Sourced by the *.sbatch scripts. Also safe to source by hand on a compute node.
#
# Why miniforge and not module python/3.11.12: the cluster's module Python is built without libffi,
# so its `_ctypes` extension is missing entirely and `import torch` dies on `import ctypes`.
# The miniforge build is self-contained. The venv is created from it (Python 3.12).
# CUDA is intentionally NOT loaded: the torch wheel bundles its own runtime.
# torch must be >= 2.7 with the cu128 build — the dg50 nodes are RTX 5090 (Blackwell, sm_120) and the
# cu124 build tops out at sm_90, which fails at runtime with "no kernel image is available".
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-/data/home/dg002863/stronghold}"

if ! command -v module >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source /etc/profile.d/modules.sh
fi
module load miniforge/25.3.1

cd "${ROOT_DIR}"

# find_node() in stronghold_sim/runtime.py prefers <repo>/.tools/node/bin/node, so keep that layout.
export STRONGHOLD_NODE="${ROOT_DIR}/.tools/node/bin/node"
export PATH="${ROOT_DIR}/.tools/node/bin:${PATH}"

export PYTHON_BIN="${PYTHON_BIN:-${ROOT_DIR}/.venv/bin/python}"
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

# Slurm pins one GPU into CUDA_VISIBLE_DEVICES, so cuda:0 is the allocated card.
export DEVICE="${DEVICE:-cuda:0}"

ulimit -n 65535 2>/dev/null || ulimit -n "$(ulimit -Hn 2>/dev/null || echo 1024)" 2>/dev/null || true

mkdir -p "${ROOT_DIR}/logs" "${ROOT_DIR}/checkpoints"
