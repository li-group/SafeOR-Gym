#!/bin/bash -l
#SBATCH --job-name=safeor-batched-cuda
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-batched-cuda-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the SafeOR-Gym repository root}"
[[ -f Benchmarks/benchmark_batched_cuda.py ]] || { echo "Submit from repository root" >&2; exit 64; }
: "${SAFEOR_PYTHON:?Set SAFEOR_PYTHON to the absolute path of the SafeOR-Gym environment interpreter}"
[[ -x "$SAFEOR_PYTHON" ]] || { echo "SAFEOR_PYTHON is not executable: $SAFEOR_PYTHON" >&2; exit 64; }

output="${SAFEOR_BENCHMARK_OUTPUT:-output/test_results/batched-cuda-${SLURM_JOB_ID:?}.json}"
mkdir -p "$(dirname "$output")"
[[ ! -e "$output" ]] || { echo "Refusing to overwrite $output" >&2; exit 73; }
export PYTHONUNBUFFERED=1
echo "job=$SLURM_JOB_ID host=$(hostname) partition=${SLURM_JOB_PARTITION:-unknown}"
nvidia-smi
"$SAFEOR_PYTHON" -m Benchmarks.benchmark_batched_cuda --output "$output" "$@"
