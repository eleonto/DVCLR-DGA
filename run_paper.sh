#!/usr/bin/env bash
set -euo pipefail

output="${1:-./results/paper_3000}"
if (( $# > 0 )); then
    shift
fi
mkdir -p -- "$output"

"${PYTHON:-python}" -u ./run_paper.py \
    --output "$output" --epochs 3000 --seeds 42 52 62 72 82 "$@" \
    2>&1 | tee -a "$output/run.log"
