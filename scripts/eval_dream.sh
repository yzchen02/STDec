#!/usr/bin/env bash
set -euo pipefail
# Dream-v0-Instruct-7B / OpenCompass
# Comment out any benchmark commands you want to skip.

# Shared generation parameters.
DREAM_OPTIONS='{
    "batch_size": 1, "batch_size_": 1, "temperature": 0,
    "alg": "confidence_threshold", "alg_temp": 0, "top_p": null, "top_k": null,
    "sigma": 1.0, "kernel_size": 5, "low_conf_threshold": 0.3,
    "high_conf_threshold": 0.9, "relax_factor": 0.85
}'

if (( $# )); then
    printf 'Edit the benchmark lines in %s, then run it without arguments.\n' "$0" >&2
    exit 2
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
eval_command=("${PYTHON_BIN:-python}" "$(dirname -- "$0")/eval.py" --model dream --generation-options "$DREAM_OPTIONS")

# BASELINE. Entropy remasking.
"${eval_command[@]}" --method baseline --task gpqa      --tokens 128 --steps 128 --block-size 64
"${eval_command[@]}" --method baseline --task gsm8k     --tokens 256 --steps 256 --block-size 32
"${eval_command[@]}" --method baseline --task humaneval --tokens 512 --steps 512 --block-size 32
"${eval_command[@]}" --method baseline --task math      --tokens 512 --steps 512 --block-size 64
"${eval_command[@]}" --method baseline --task mbpp      --tokens 512 --steps 512 --block-size 32

# STDEC. Spatial and temporal thresholds.
"${eval_command[@]}" --method stdec    --task gpqa      --tokens 128 --steps 128 --block-size 64
"${eval_command[@]}" --method stdec    --task gsm8k     --tokens 256 --steps 256 --block-size 32
"${eval_command[@]}" --method stdec    --task humaneval --tokens 512 --steps 512 --block-size 32
"${eval_command[@]}" --method stdec    --task math      --tokens 512 --steps 512 --block-size 64
"${eval_command[@]}" --method stdec    --task mbpp      --tokens 512 --steps 512 --block-size 32
