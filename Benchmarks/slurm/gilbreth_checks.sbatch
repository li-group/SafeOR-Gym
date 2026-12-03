#!/bin/bash -l
#SBATCH --job-name=safeor-check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
mode=${1:-}
case "$mode" in
    startup|qwen|qwen-heldout|qwen-debug|cuda|omnisafe|all|stage2|stage2-train|planning) ;;
    *) echo "Usage: sbatch ... $0 {startup|qwen|qwen-heldout|qwen-debug|cuda|omnisafe|all|stage2|stage2-train|planning}" >&2; exit 64 ;;
esac
cd "${SLURM_SUBMIT_DIR:?Submit from the SafeOR-Gym repository root}"
[[ -f Benchmarks/check_pre_harness.py ]] || { echo "Submit from repository root" >&2; exit 64; }
out="output/test_results/gilbreth-${SLURM_JOB_ID:?}-$mode"
mkdir -p output/test_results
mkdir "$out"
exec > >(tee "$out/job.log") 2>&1
echo "job=$SLURM_JOB_ID mode=$mode host=$(hostname) partition=${SLURM_JOB_PARTITION:-unknown}"
git rev-parse HEAD || true
nvidia-smi || true
export PYTHONUNBUFFERED=1
server_pid=

stop_qwen() {
    if [[ -z "$server_pid" ]]; then return; fi
    kill -TERM -- "-$server_pid" 2>/dev/null || true
    for ((i=0; i<15; i++)); do
        if ! kill -0 -- "-$server_pid" 2>/dev/null; then break; fi
        sleep 1
    done
    kill -KILL -- "-$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
    server_pid=
}

resolve_forecast_variant() {
    local variant="${SAFEOR_FORECAST_VARIANT:-deterministic}"
    case "$variant" in
        deterministic|stochastic) printf '%s\n' "$variant" ;;
        *)
            echo "SAFEOR_FORECAST_VARIANT must be deterministic or stochastic, got: $variant" >&2
            return 64
            ;;
    esac
}
trap stop_qwen EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

start_qwen() {
    export HF_HOME="${HF_HOME:-${RCAC_SCRATCH:?}/s2cip-cache/huggingface}"
    export S2CIP_INFERENCE_VENV="${S2CIP_INFERENCE_VENV:-$RCAC_SCRATCH/S2CIP-venvs/inference}"
    export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1
    local port=8000
    if [[ "$mode" == stage2 || "$mode" == planning ]]; then
        SAFEOR_QWEN_PORT="$("$SAFEOR_PYTHON" -c 'import socket; sock = socket.socket(); sock.bind(("127.0.0.1", 0)); print(sock.getsockname()[1]); sock.close()')" || {
            echo "Could not choose a free localhost port for the Stage 2 Qwen server" >&2
            return 1
        }
        export SAFEOR_QWEN_PORT
        port="$SAFEOR_QWEN_PORT"
    fi
    local revision=c202236235762e1c871ad0ccb60c8ee5ba337b9a
    local budget=${QWEN_STARTUP_SECONDS:-900}
    [[ "$budget" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid QWEN_STARTUP_SECONDS"; return 64; }
    [[ -x "$S2CIP_INFERENCE_VENV/bin/vllm" ]] || { echo "vLLM executable missing"; return 1; }
    if curl -sS --max-time 2 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then
        echo "Port $port already has an HTTP listener"; return 1
    fi
    echo "Qwen revision=$revision port=$port HF_HOME=$HF_HOME startup_timeout=${budget}s"
    setsid "$S2CIP_INFERENCE_VENV/bin/vllm" serve Qwen/Qwen3.5-9B \
        --revision "$revision" --host 127.0.0.1 --port "$port" --max-model-len "${QWEN_MAX_MODEL_LEN:-4096}" \
        > "$out/vllm.log" 2>&1 &
    server_pid=$!
    local deadline=$((SECONDS + budget)) ready=0
    while ((SECONDS < deadline)); do
        if ! kill -0 "$server_pid" 2>/dev/null; then
            echo "vLLM exited during startup"; tail -n 60 "$out/vllm.log"; return 1
        fi
        if curl -fsS --max-time 2 "http://127.0.0.1:$port/v1/models" \
            > "$out/models.json" 2>/dev/null; then ready=1; break; fi
        sleep 3
    done
    if (( ! ready )); then
        echo "vLLM readiness timed out"; tail -n 60 "$out/vllm.log"; return 1
    fi
    curl --fail-with-body --silent --show-error --max-time 120 \
        "http://127.0.0.1:$port/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d '{"model":"Qwen/Qwen3.5-9B","messages":[{"role":"user","content":"Return JSON with key ready and boolean true."}],"chat_template_kwargs":{"enable_thinking":false},"response_format":{"type":"json_object"},"max_tokens":64,"temperature":0}' \
        > "$out/startup-response.json" || return $?
    "$S2CIP_INFERENCE_VENV/bin/python" -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    content = json.load(stream)["choices"][0]["message"]["content"]
if json.loads(content).get("ready") is not True:
    sys.exit("Unexpected startup response")
' "$out/startup-response.json"
}

run_check() {
    local check=$1
    shift
    if [[ -z "${SAFEOR_PYTHON:-}" || ! -x "$SAFEOR_PYTHON" ]]; then
        echo "Set SAFEOR_PYTHON to the absolute path of the SafeOR-Gym environment interpreter"
        return 64
    fi
    "$SAFEOR_PYTHON" -m Benchmarks.check_pre_harness "$check" --output "$out/$check" "$@"
}

run_qwen() {
    local rc=0
    start_qwen && run_check llm --local-llm --llm-backend vllm "$@" || rc=$?
    stop_qwen
    return "$rc"
}

case "$mode" in
    startup) start_qwen ;;
    qwen) run_qwen ;;
    qwen-heldout) run_qwen --ppo-panel ;;
    qwen-debug) run_qwen --debug-episode "${2:-0}" ;;
    stage2-train)
        : "${SAFEOR_PYTHON:?Set SAFEOR_PYTHON to the SafeOR environment interpreter}"
        : "${2:?Supply a directory for Stage 2 OmniSafe checkpoints}"
        forecast_variant="$(resolve_forecast_variant)" || exit $?
        echo "forecast_variant=$forecast_variant"
        train_rc=0
        "$SAFEOR_PYTHON" -m Benchmarks.RL.train --rl-root "$2" \
            --family "${3:-all}" --algorithm all --difficulty m --run-index 0 \
            --device "${STAGE2_RL_DEVICE:-cpu}" \
            --forecast-variant "$forecast_variant" || train_rc=$?
        if [[ -f "$2/panel-run-000.json" ]]; then
            cp -- "$2/panel-run-000.json" "$out/training-panel.json"
        fi
        exit "$train_rc"
        ;;
    stage2)
        : "${SAFEOR_PYTHON:?Set SAFEOR_PYTHON to the SafeOR environment interpreter}"
        : "${2:?Supply the completed Stage 2 OmniSafe checkpoint directory}"
        forecast_variant="$(resolve_forecast_variant)" || exit $?
        echo "forecast_variant=$forecast_variant"
        export QWEN_MAX_MODEL_LEN="${QWEN_MAX_MODEL_LEN:-8192}"
        stage2_rc=0
        solver="${STAGE2_SOLVER:-gurobi_direct}"
        read -r -a policies <<< "${STAGE2_POLICIES:-rolling lp ppo ppolag sac qwen}"
        if [[ "$solver" == gurobi* && " ${policies[*]} " =~ [[:space:]](rolling|lp)[[:space:]] ]]; then
            if ! module load gurobi; then
                echo "Gurobi module load failed. Check module spider gurobi and the solver errors."
            fi
        fi
        if [[ " ${policies[*]} " == *" qwen "* ]] && ! start_qwen; then
            echo "Qwen startup failed. Running the solver and RL comparisons."
            stop_qwen
            remaining=()
            for policy in "${policies[@]}"; do
                if [[ "$policy" != qwen ]]; then remaining+=("$policy"); fi
            done
            policies=("${remaining[@]}")
            stage2_rc=1
        fi
        if (( ${#policies[@]} == 0 )); then exit "$stage2_rc"; fi
        "$SAFEOR_PYTHON" -m Benchmarks.run_stage2_comparison --rl-root "$2" \
            --solver "$solver" \
            --output "$out/comparison" --family "${3:-all}" --episodes "${4:-10}" \
            --forecast-variant "$forecast_variant" \
            --policies "${policies[@]}" || stage2_rc=$?
        exit "$stage2_rc"
        ;;
    planning)
        : "${SAFEOR_PYTHON:?Set SAFEOR_PYTHON to the SafeOR environment interpreter}"
        shift
        export QWEN_MAX_MODEL_LEN="${QWEN_MAX_MODEL_LEN:-8192}"
        solver="${SAFEOR_PLANNING_SOLVER:-gurobi_direct}"
        read -r -a policies <<< "${SAFEOR_PLANNING_POLICIES:-rolling_lp rolling_milp qwen}"
        if [[ "$solver" == gurobi* && " ${policies[*]} " =~ [[:space:]](rolling_lp|rolling_milp|oracle)[[:space:]] ]]; then
            module load gurobi || echo "Gurobi module load failed. Solver errors will be recorded."
        fi
        planning_rc=0
        if [[ " ${policies[*]} " == *" qwen "* ]] && ! start_qwen; then
            echo "Qwen startup failed. Running the remaining planning policies."
            stop_qwen
            remaining=()
            for policy in "${policies[@]}"; do
                if [[ "$policy" != qwen ]]; then remaining+=("$policy"); fi
            done
            policies=("${remaining[@]}")
            planning_rc=1
        fi
        if (( ${#policies[@]} )); then
            "$SAFEOR_PYTHON" -m Benchmarks.run_planning_comparison "$@" \
                --solver "$solver" --policies "${policies[@]}" --output "$out/comparison" || planning_rc=$?
        fi
        printf 'planning=%s\n' "$planning_rc" > "$out/status.txt"
        exit "$planning_rc"
        ;;
    cuda) run_check cuda ;;
    omnisafe) run_check rl --train ;;
    all)
        startup_rc=0 qwen_rc=0 cuda_rc=0 rl_rc=0
        start_qwen > "$out/startup.log" 2>&1 || startup_rc=$?
        if ((startup_rc == 0)); then
            run_check llm --local-llm --llm-backend vllm || qwen_rc=$?
        else
            qwen_rc=skipped
            echo "Qwen rollout skipped after startup failure. See $out/startup.log and vllm.log if present."
        fi
        stop_qwen
        run_check cuda || cuda_rc=$?
        run_check rl --train || rl_rc=$?
        printf 'startup=%s\nqwen=%s\ncuda=%s\nomnisafe=%s\n' \
            "$startup_rc" "$qwen_rc" "$cuda_rc" "$rl_rc" | tee "$out/status.txt"
        if ((startup_rc != 0)); then exit 1; fi
        for rc in "$qwen_rc" "$cuda_rc" "$rl_rc"; do
            if ((rc != 0 && rc != 2)); then exit 1; fi
        done
        if ((qwen_rc || cuda_rc || rl_rc)); then exit 2; fi
        ;;
esac
