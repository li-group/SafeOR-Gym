#!/bin/bash -l

# Submit the four RTN/STN x forecast-variant cells as independent train/eval
# chains on Gilbreth. Run this from any directory in the SafeOR-Gym checkout.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: Benchmarks/slurm/submit_network_panel.sh [OPTIONS]

Submit medium held-out RTN/STN comparisons for deterministic and stochastic
forecasts. Fresh RL training is the default. Each cell gets its own checkpoint
root, training job, and evaluation job; evaluation uses afterany so solver,
Qwen, and other policy evidence is still collected if training fails.

Options:
  --root PATH     Run root. Fresh runs require a new path; reuse reads existing
                  checkpoints from PATH/{deterministic,stochastic}/.
  --reuse         Skip training and evaluate checkpoints under --root.
  --random        Add the random policy to the default policy list.
  --episodes N    Held-out episodes per policy (default: 10).
  --partition P   Gilbreth partition (default: SBATCH_PARTITION or a100-40gb).
  -h, --help      Show this help.

Required environment:
  SAFEOR_PYTHON   Executable for the SafeOR-Gym environment on Gilbreth.
  RCAC_SCRATCH    Required when --root is omitted.

Default policies: rolling lp periodic qwen ppo ppolag sac
Solver selection follows STAGE2_SOLVER (default: gurobi_direct).

The submission ledger records job IDs, dependencies, checkpoint roots, and
evidence paths. Evaluation evidence is written below
output/test_results/gilbreth-JOBID-stage2/comparison/.
EOF
}

die() {
    echo "submit_network_panel: $*" >&2
    exit 64
}

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd -- "$repo_root"
[[ -f Benchmarks/slurm/gilbreth_checks.sbatch ]] || die "gilbreth_checks.sbatch is missing"

run_root=""
reuse=0
include_random=0
episodes=10
partition="${SBATCH_PARTITION:-a100-40gb}"
while (($#)); do
    case "$1" in
        --root)
            (($# >= 2)) || die "--root requires a path"
            run_root="$2"
            shift 2
            ;;
        --reuse)
            reuse=1
            shift
            ;;
        --random)
            include_random=1
            shift
            ;;
        --episodes)
            (($# >= 2)) || die "--episodes requires a positive integer"
            episodes="$2"
            shift 2
            ;;
        --partition)
            (($# >= 2)) && [[ -n "$2" && "$2" != -* ]] || die "--partition requires a partition name"
            partition="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage >&2
            die "unknown option: $1"
            ;;
    esac
done

[[ "$episodes" =~ ^[1-9][0-9]*$ ]] || die "--episodes must be a positive integer"
if ((reuse)) && [[ -z "$run_root" ]]; then
    die "--reuse requires --root PATH"
fi
[[ -n "${SAFEOR_PYTHON:-}" ]] || die "set SAFEOR_PYTHON to the SafeOR-Gym interpreter"
[[ -x "$SAFEOR_PYTHON" ]] || die "SAFEOR_PYTHON is not executable: $SAFEOR_PYTHON"
command -v sbatch >/dev/null 2>&1 || die "sbatch is not available; run this on a Gilbreth login node"

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
if [[ -z "$run_root" ]]; then
    : "${RCAC_SCRATCH:?set RCAC_SCRATCH or pass --root PATH}"
    run_root="${RCAC_SCRATCH%/}/safeor-stage1-network-panel-${stamp}-$$"
fi
[[ "$run_root" != "/" ]] || die "the filesystem root cannot be used as the run root"
[[ "$run_root" != */ ]] || run_root="${run_root%/}"
[[ "$run_root" == /* ]] || run_root="$repo_root/$run_root"
root_parent="$(dirname -- "$run_root")"
root_name="$(basename -- "$run_root")"
if ((reuse)); then
    [[ -d "$root_parent" ]] || die "reuse root parent does not exist: $root_parent"
else
    mkdir -p -- "$root_parent"
fi
root_parent="$(cd -- "$root_parent" && pwd -P)"
run_root="$root_parent/$root_name"

if ((reuse)); then
    [[ -d "$run_root" ]] || die "reuse root does not exist: $run_root"
else
    [[ ! -e "$run_root" && ! -L "$run_root" ]] || die "fresh run root already exists: $run_root"
    mkdir -- "$run_root"
fi

manifest="$run_root/submission-${stamp}-$$.tsv"
printf 'kind\tfamily\tvariant\tjob_id\tdependency\tcheckpoint_root\tevidence_path\tslurm_output\n' > "$manifest"

policies=(rolling lp periodic qwen ppo ppolag sac)
if ((include_random)); then
    policies+=(random)
fi
policy_list="${policies[*]}"
solver="${STAGE2_SOLVER:-gurobi_direct}"

submit_job() {
    local job_name="$1"
    shift
    local response job_id
    if ! response="$(sbatch --parsable --partition="$partition" --export=ALL --job-name="$job_name" \
        --output='slurm-network-%j.out' "$@")"; then
        return 1
    fi
    job_id="${response%%;*}"
    [[ "$job_id" =~ ^[0-9]+$ ]] || {
        echo "sbatch returned an unexpected job ID: $response" >&2
        return 1
    }
    printf '%s' "$job_id"
}

submit_eval_job() {
    local job_name="$1" variant_root="$2" family="$3" episode_count="$4"
    local dependency="${5:-}"
    local -a dependency_args=()
    if [[ -n "$dependency" ]]; then
        dependency_args=(--dependency="$dependency")
    fi
    submit_job "$job_name" "${dependency_args[@]}" \
        Benchmarks/slurm/gilbreth_checks.sbatch \
        stage2 "$variant_root" "$family" "$episode_count"
}

echo "Submitting network panel: root=$run_root partition=$partition episodes=$episodes solver=$solver policies=[$policy_list] reuse=$reuse"
echo "Submission ledger: $manifest"

submission_failures=0
for variant in deterministic stochastic; do
    export SAFEOR_FORECAST_VARIANT="$variant"
    export STAGE2_POLICIES="$policy_list"
    variant_root="$run_root/$variant"
    for family in rtn stn; do
        train_id="reused"
        if ((!reuse)); then
            if train_id="$(submit_job "safeor-${family}-${variant}-train" \
                Benchmarks/slurm/gilbreth_checks.sbatch \
                stage2-train "$variant_root" "$family")"; then
                printf 'train\t%s\t%s\t%s\t-\t%s\toutput/test_results/gilbreth-%s-stage2-train\tslurm-network-%s.out\n' \
                    "$family" "$variant" "$train_id" "$variant_root" "$train_id" "$train_id" >> "$manifest"
                echo "TRAIN  $family/$variant job=$train_id checkpoints=$variant_root evidence=output/test_results/gilbreth-${train_id}-stage2-train"
            else
                submission_failures=$((submission_failures + 1))
                train_id=""
                printf 'train_failed\t%s\t%s\t-\tsubmission-failed\t%s\t-\t-\n' \
                    "$family" "$variant" "$variant_root" >> "$manifest"
                echo "Training submission failed for $family/$variant; continuing with an unblocked evaluation. Ledger: $manifest" >&2
            fi
        else
            printf 'reuse\t%s\t%s\t-\t-\t%s\t%s/%s/*/run-000/evidence.json\t-\n' \
                "$family" "$variant" "$variant_root" "$variant_root" "$family" >> "$manifest"
            echo "REUSE  $family/$variant checkpoints=$variant_root"
        fi

        if ((reuse)); then
            dependency="reused-checkpoints"
            dependency_arg=""
        elif [[ -n "$train_id" ]]; then
            dependency="afterany:${train_id}"
            dependency_arg="$dependency"
        else
            dependency="train-submission-failed"
            dependency_arg=""
        fi
        if eval_id="$(submit_eval_job "safeor-${family}-${variant}-eval" \
            "$variant_root" "$family" "$episodes" "$dependency_arg")"; then
            printf 'eval\t%s\t%s\t%s\t%s\t%s\toutput/test_results/gilbreth-%s-stage2/comparison\tslurm-network-%s.out\n' \
                "$family" "$variant" "$eval_id" "$dependency" "$variant_root" "$eval_id" "$eval_id" >> "$manifest"
            echo "EVAL   $family/$variant job=$eval_id dependency=$dependency evidence=output/test_results/gilbreth-${eval_id}-stage2/comparison"
        else
            submission_failures=$((submission_failures + 1))
            printf 'eval_failed\t%s\t%s\t-\t%s\t%s\t-\t-\n' \
                "$family" "$variant" "$dependency" "$variant_root" >> "$manifest"
            echo "Evaluation submission failed for $family/$variant; continuing. Ledger: $manifest" >&2
        fi
    done
done

if ((submission_failures)); then
    echo "Finished with $submission_failures Slurm submission failure(s). Successful IDs and evidence locations: $manifest" >&2
    exit 1
fi
echo "Submitted all four cells. Full IDs and evidence locations: $manifest"
