#!/bin/bash -l
#SBATCH --job-name=safeor-cuda-profile
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-8%3
#SBATCH --output=slurm-cuda-profile-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the SafeOR-Gym root}"
: "${SAFEOR_PYTHON:?Set SAFEOR_PYTHON to the SafeOR interpreter}"
families=(asu rtn unit_commitment)
instances=(m xl xxl)
index=${SLURM_ARRAY_TASK_ID:?}
family=${families[index % 3]}
instance=${instances[index / 3]}
output="output/test_results/cuda-profile-${SLURM_ARRAY_JOB_ID}-${family}-${instance}"
nvidia-smi
"$SAFEOR_PYTHON" -u -m Benchmarks.profile_batched_rollouts \
    --family "$family" --instance "$instance" --output "$output"
