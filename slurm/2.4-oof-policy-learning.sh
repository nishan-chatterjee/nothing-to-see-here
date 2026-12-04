#!/usr/bin/env bash
# Execute the approved OOF cohort through the canonical worker queue, then fit frozen policies.
set -eo pipefail

suite=core
protocol=clean
phase=
gpus=
resume=0
dry=0
smoke=0
manifest=
selectors=()
retry=()
while (($#)); do
    case "$1" in
        --suite|--protocol|--phase|--gpus|--model|--strategy|--group|--aggregation|--manifest)
            (($# >= 2)) && [[ "$2" != --* ]] || { printf 'Missing %s value\n' "$1" >&2; exit 2; }
            case "$1" in
                --suite) suite=$2 ;;
                --protocol) protocol=$2 ;;
                --phase) phase=$2 ;;
                --gpus) gpus=$2 ;;
                --manifest) manifest=$2 ;;
                *) selectors+=("$1" "$2") ;;
            esac
            shift 2 ;;
        --dry-run) dry=1; shift ;;
        --resume) resume=1; shift ;;
        --retry-failed) retry=(--retry-failed); shift ;;
        --smoke) smoke=1; shift ;;
        --help)
            printf '%s\n' 'Usage: slurm/2.4-oof-policy-learning.sh --phase encoders|policies --gpus 0,1 [--suite baseline|semantic|core|full] [--resume] [--dry-run]' \
                'Smoke encoder selectors use --smoke. To evaluate an isolated fixture, supply --smoke --manifest FILE.'
            exit 0 ;;
        *) printf 'Unsupported option: %s\n' "$1" >&2; exit 2 ;;
    esac
done
[[ "$protocol" == clean && "$suite" =~ ^(baseline|semantic|core|full)$ && "$gpus" =~ ^[0-9]+(,[0-9]+)*$ ]] || exit 2
if (( ! smoke && ${#selectors[@]} )); then
    printf 'Production OOF selection uses the entire declared suite. Fixture selectors require --smoke.\n' >&2
    exit 2
fi
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
source /opt/easybuild/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate absa
set -u
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python_bin=${PYTHON_BIN:-python}
design=outputs/oof-policy-learning/3-fold-assessment/split-manifest.json
case "$phase" in
    encoders)
        [[ -z "$manifest" ]] || { printf 'Encoder phase generates the scoped manifest.\n' >&2; exit 2; }
        if ((!dry)) || [[ ! -f "$design" ]]; then
            "$python_bin" scripts/2.4-oof-design.py --freeze-encoder-design "$design"
        fi
        args=(--protocol clean --phase all --oof "$design" --gpus "$gpus" --suite "$suite")
        if ((resume)); then args+=(--resume); fi
        if ((dry)); then args+=(--dry-run); fi
        if ((smoke)); then args+=(--smoke); fi
        exec bash slurm/2.1-training-encoders.sh "${args[@]}" "${selectors[@]}" "${retry[@]}" ;;
    policies)
        args=(--suite "$suite")
        if ((smoke)); then
            [[ -f "$manifest" ]] || { printf 'Fixture policy phase requires --manifest.\n' >&2; exit 2; }
            args+=(--fixture)
        fi
        if [[ -n "$manifest" ]]; then args+=(--manifest "$manifest"); fi
        if ((dry)); then
            "$python_bin" scripts/2.4-oof-policy-learning.py verify-cohort "${args[@]}"
        else
            "$python_bin" scripts/2.4-oof-policy-learning.py fit "${args[@]}"
            "$python_bin" scripts/2.4-oof-policy-learning.py evaluate "${args[@]}"
            "$python_bin" scripts/2.4-oof-policy-learning.py benchmark "${args[@]}" --device "${gpus%%,*}"
        fi ;;
    *) printf 'Select --phase encoders or --phase policies.\n' >&2; exit 2 ;;
esac
