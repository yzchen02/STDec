#!/usr/bin/env bash
set -euo pipefail
# LaViDa-Reason / lmms-eval
# Comment out any benchmark commands you want to skip.

# Optional judge settings. Fill in the full Chat Completions URL and API key.
LAVIDA_JUDGE_URL=""
LAVIDA_JUDGE_KEY=""

# Shared generation parameters.
LAVIDA_OPTIONS='{
    "batch_size": 1, "temperature": 0, "remasking": "low_confidence",
    "prefix_lm": false, "schedule": "shift", "schedule__shift": 0.33,
    "sigma": 1.0, "kernel_size": 5, "low_conf_threshold": 0.3,
    "high_conf_threshold": 0.9, "relax_factor": 0.85
}'

if (( $# )); then
    printf 'Edit the benchmark lines in %s, then run it without arguments.\n' "$0" >&2
    exit 2
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
eval_command=("${PYTHON_BIN:-python}" "$(dirname -- "$0")/eval.py" --model lavida --generation-options "$LAVIDA_OPTIONS")

"${eval_command[@]}" --check-only

# Prompt the first time an enabled benchmark uses the external judge.
run_with_judge() {
    OPENAI_API_URL="${LAVIDA_JUDGE_URL:-${OPENAI_API_URL:-}}"
    OPENAI_API_KEY="${LAVIDA_JUDGE_KEY:-${OPENAI_API_KEY:-}}"
    if [[ -t 0 && -z $OPENAI_API_URL ]]; then
        read -r -p 'LaViDa Chat Completions URL > ' OPENAI_API_URL
    fi
    if [[ -t 0 && -n $OPENAI_API_URL && -z $OPENAI_API_KEY ]]; then
        read -r -s -p 'LaViDa API key (hidden) > ' OPENAI_API_KEY
        printf '\n' >&2
    fi
    if [[ -z $OPENAI_API_URL || -z $OPENAI_API_KEY ]]; then
        printf 'Fill in LAVIDA_JUDGE_URL and LAVIDA_JUDGE_KEY, or export OPENAI_API_URL and OPENAI_API_KEY.\n' >&2
        return 2
    fi
    export OPENAI_API_URL OPENAI_API_KEY
    "${eval_command[@]}" "$@"
}

# BASELINE. Scheduled low-confidence top-k.
run_with_judge       --method baseline --task mathvista_testmini_format          --tokens 512 --steps 512 --block-size 512
"${eval_command[@]}" --method baseline --task mathvision_testmini                --tokens 512 --steps 512 --block-size 512
run_with_judge       --method baseline --task mathverse_testmini_vision_dominant --tokens 512 --steps 512 --block-size 512

# STDEC. Spatial and temporal thresholds.
run_with_judge       --method stdec    --task mathvista_testmini_format          --tokens 512 --steps 512 --block-size 512
"${eval_command[@]}" --method stdec    --task mathvision_testmini                --tokens 512 --steps 512 --block-size 512
run_with_judge       --method stdec    --task mathverse_testmini_vision_dominant --tokens 512 --steps 512 --block-size 512
