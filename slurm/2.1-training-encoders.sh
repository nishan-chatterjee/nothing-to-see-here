#!/usr/bin/env bash
# Run one manifest-bound worker per selected GPU in an existing Slurm allocation.
set -e

usage() {
    cat <<'HELP'
Usage: bash slurm/2.1-training-encoders.sh --gpus 0,1,2,3 [options]
  --protocol original|clean|both     Default: both
  --model MODEL|all --strategy STRATEGY|all
  --suite baseline|semantic|core|full  Default: core for non-fixture runs
  --group A|B|C|D|E [repeatable] --aggregation AGGREGATION|all
  --seed SEED | --seeds SEED,SEED     Production defaults: 1729,6174,8191
  --phase train|evaluate|all         Default: all
  --resume [--retry-failed]           Resume incomplete runs and skip verified stages
  --dry-run                         Verify inputs and print resolved worker commands
  --smoke                           Use isolated training-derived fixtures at seed 1729
  --smoke-epochs 1|2                Default: 1
  --benchmark-updates N              Original smoke steady updates, default: 12
  --manifest FILE --benchmark-summary FILE --smoke-root DIRECTORY
  --oof FILE                        Use a frozen clean development and assessment design
HELP
}

phase=all
dry_run=0
resume=0
gpu_arg=
seed_option=
prepare_options=()
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --gpus|--phase|--protocol|--model|--strategy|--seed|--seeds|--manifest|--benchmark-summary|--smoke-root|--smoke-epochs|--benchmark-updates|--suite|--group|--aggregation|--oof)
            if (($# < 2)) || [[ "$2" == --* ]]; then
                printf 'Missing value for %s\n' "$1" >&2
                exit 2
            fi
            case "$1" in
                --gpus) gpu_arg=$2 ;;
                --phase) phase=$2 ;;
                --seed|--seeds)
                    if [[ -n $seed_option || ( $1 == --seed && $2 == *,* ) ]]; then
                        printf 'Use --seed for one seed or --seeds for a list\n' >&2
                        exit 2
                    fi
                    seed_option=$1
                    ;;
            esac
            prepare_options+=("$1" "$2")
            shift 2
            ;;
        --dry-run|--resume|--retry-failed|--smoke)
            case "$1" in
                --dry-run) dry_run=1 ;;
                --resume) resume=1 ;;
            esac
            prepare_options+=("$1")
            shift
            ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done
if [[ -z $gpu_arg ]]; then
    usage >&2
    exit 2
fi

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/easybuild/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate absa
set -euo pipefail
cd "$project_root"

PYTHON_BIN=${PYTHON_BIN:-python}
entry=scripts/2.1-training-encoders.py
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
# Each background worker receives its own process group for targeted cleanup.
set -m
session=$(mktemp -d)
declare -a gpus=()
declare -A uuids=() pids=() run_ids=() started=()
root=
active_phase=
stop_status=0
launch_failed=0
activated=0
summary_written=0

artifacts() {
    OPENBLAS_NUM_THREADS=1 "$PYTHON_BIN" "$entry" queue-artifacts --session "$session" "$@"
}

finish_slot() {
    local gpu=$1 code=$2
    shift 2
    local pid=${pids[$gpu]} run=${run_ids[$gpu]} start=${started[$gpu]} event_code=0
    unset 'pids[$gpu]' 'run_ids[$gpu]' 'started[$gpu]'
    artifacts event --event finish --phase "$active_phase" --gpu "$gpu"         --pid "$pid" --run-id "$run" --start-utc "$start" --exit-code "$code" "$@" || event_code=$?
    case "$event_code" in
        0) ;;
        10) launch_failed=1 ;;
        *) return "$event_code" ;;
    esac
}

cleanup() {
    local code=$1 gpu pid worker_code deadline keep_waiting
    trap - EXIT
    trap '' INT TERM HUP
    set +e
    if ((stop_status)); then
        code=$stop_status
    fi
    for gpu in "${gpus[@]}"; do
        pid=${pids[$gpu]:-}
        [[ -n $pid ]] || continue
        if kill -0 "$pid" 2>/dev/null; then
            kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
        fi
    done
    deadline=$((SECONDS + 15))
    while ((SECONDS < deadline)); do
        keep_waiting=0
        for pid in "${pids[@]}"; do
            if kill -0 "$pid" 2>/dev/null; then keep_waiting=1; fi
        done
        ((keep_waiting)) || break
        sleep 0.2
    done
    for gpu in "${gpus[@]}"; do
        pid=${pids[$gpu]:-}
        [[ -n $pid ]] || continue
        if kill -0 "$pid" 2>/dev/null; then
            kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null
        fi
        worker_code=0
        wait "$pid" || worker_code=$?
        if ((worker_code == 0)); then
            finish_slot "$gpu" "$worker_code"
        else
            finish_slot "$gpu" "$worker_code" --interrupted
        fi
    done
    if ((activated && !summary_written)); then
        if [[ -n $active_phase ]]; then
            artifacts progress --phase "$active_phase" || true
        fi
        artifacts summary || true
    fi
    rm -rf -- "$session"
    exit "$code"
}

trap 'cleanup "$?"' EXIT
trap 'stop_status=130' INT
trap 'stop_status=143' TERM
trap 'stop_status=129' HUP

check_stop() {
    if ((stop_status)); then exit "$stop_status"; fi
}

OPENBLAS_NUM_THREADS=1 "$PYTHON_BIN" "$entry" prepare --session "$session" "${prepare_options[@]}"
check_stop
read -r root < "$session/root"
read -r manifest < "$session/manifest"
evaluation_plan=$root/evaluation-plan.json
if [[ -f $session/evaluation-plan ]]; then read -r evaluation_plan < "$session/evaluation-plan"; fi
while IFS=$'\t' read -r gpu uuid; do
    gpus+=("$gpu")
    uuids[$gpu]=$uuid
done < "$session/gpus.tsv"
if ((${#gpus[@]} == 0)); then
    printf 'No GPU assignment in the verified schedule\n' >&2
    exit 1
fi

# Hold the coordinator lock through shutdown. Workers inherit it, so a new
# launcher cannot adopt this output root until the last owned process exits.
if ((!dry_run)); then
    mkdir -p -- "$root"
    exec 9>>"$root/_launcher.lock"
    flock -n 9 || { printf 'Another launcher owns %s\n' "$root" >&2; exit 1; }
    gpu_lock_dir="$project_root/outputs/.encoder-gpu-locks"
    mkdir -p -- "$gpu_lock_dir"
    for gpu in "${gpus[@]}"; do
        exec {gpu_lock}>>"$gpu_lock_dir/${uuids[$gpu]}.lock"
        flock -n "$gpu_lock" || { printf 'GPU %s is reserved by another encoder launcher\n' "$gpu" >&2; exit 1; }
    done
    artifacts activate
    activated=1
fi

build_command() {
    command=("$PYTHON_BIN" -u "$entry" worker --manifest "$manifest" --run-id "$run_id"
        --model "$model" --strategy "$strategy" --protocol "$protocol" --seed "$seed"
        --epochs "$epochs" --output-root "$root" --phase "$active_phase")
    if ((resume)); then command+=(--resume); fi
    if [[ $active_phase == evaluate ]]; then command+=(--evaluation-plan "$evaluation_plan"); fi
}

ensure_gpu_free() {
    local processes reported_uuid reported_pid
    processes=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)
    while IFS=',' read -r reported_uuid reported_pid; do
        if [[ $reported_uuid == "$1" && $reported_pid =~ ^[[:space:]]*[0-9]+[[:space:]]*$ ]]; then
            printf 'GPU %s is now occupied by another process (%s)\n' "$1" "$reported_pid" >&2
            return 1
        fi
    done <<< "$processes"
}

run_phase() {
    active_phase=$1
    local -a rows=() command=()
    local row gpu uuid pid code log index=0 next_progress=0
    local run_id key relative protocol model strategy seed epochs
    artifacts queue --phase "$active_phase"
    mapfile -t rows < "$session/$active_phase.tsv"
    if [[ -f $session/$active_phase.blocked ]]; then launch_failed=1; fi
    if ((dry_run)); then
        for row in "${rows[@]}"; do
            IFS=$'\t' read -r run_id key relative protocol model strategy seed epochs <<< "$row"
            gpu=${gpus[$((index % ${#gpus[@]}))]}
            build_command
            printf 'Hypothetical GPU %s | %s | CUDA_VISIBLE_DEVICES=%q ' "$gpu" "$key" "${uuids[$gpu]}"
            printf '%q ' "${command[@]}"
            printf '>> %q 2>&1\n' "$root/$relative/launcher-$active_phase.log"
            index=$((index + 1))
        done
        return 0
    fi
    while ((index < ${#rows[@]} || ${#pids[@]} > 0)); do
        check_stop
        for gpu in "${gpus[@]}"; do
            pid=${pids[$gpu]:-}
            if [[ -n $pid ]] && ! kill -0 "$pid" 2>/dev/null; then
                code=0
                wait "$pid" || code=$?
                finish_slot "$gpu" "$code"
            fi
        done
        for gpu in "${gpus[@]}"; do
            check_stop
            if [[ -n ${pids[$gpu]:-} ]] || ((index >= ${#rows[@]})); then continue; fi
            IFS=$'\t' read -r run_id key relative protocol model strategy seed epochs <<< "${rows[$index]}"
            uuid=${uuids[$gpu]}
            ensure_gpu_free "$uuid"
            build_command
            log="$root/$relative/launcher-$active_phase.log"
            mkdir -p -- "${log%/*}"
            started[$gpu]=$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)
            run_ids[$gpu]=$run_id
            printf '\n%s GPU %s %s\n' "${started[$gpu]}" "$gpu" "$uuid" >> "$log"
            CUDA_VISIBLE_DEVICES="$uuid" SENSDOC_GPU_UUID="$uuid" SENSDOC_LAUNCHER_PID="$$"                 "${command[@]}" </dev/null >>"$log" 2>&1 &
            pids[$gpu]=$!
            artifacts event --event start --phase "$active_phase" --gpu "$gpu"                 --pid "${pids[$gpu]}" --run-id "$run_id" --start-utc "${started[$gpu]}"
            index=$((index + 1))
        done
        if ((SECONDS >= next_progress)); then
            artifacts progress --phase "$active_phase" || printf 'Progress snapshot unavailable\n' >&2
            next_progress=$((SECONDS + 10))
        fi
        if ((${#pids[@]} > 0)); then sleep 0.25; fi
    done
    artifacts progress --phase "$active_phase" || printf 'Progress snapshot unavailable\n' >&2
}

if [[ $phase != evaluate ]]; then
    run_phase train
fi
check_stop
if [[ $phase != train ]] && ((!launch_failed)); then
    if ((dry_run)); then
        printf 'Evaluation will first require a complete validation cohort for each selected protocol.\n'
    else
        artifacts freeze
    fi
    check_stop
    run_phase evaluate
fi
check_stop
if ((!dry_run)); then
    if ((launch_failed)); then
        artifacts summary || true
    else
        artifacts summary --success || launch_failed=1
    fi
    summary_written=1
fi
exit "$launch_failed"
