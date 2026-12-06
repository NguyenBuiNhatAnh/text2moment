#!/usr/bin/env bash
# Usage: bash scripts/eval_val.sh <submission.jsonl> <save_name>
set -e
cd "$(dirname "$0")/../moment_detr"
PYTHONPATH=$PYTHONPATH:. python standalone_eval/eval.py \
  --submission_path "$1" \
  --gt_path data/highlight_val_release.jsonl \
  --save_path "../results/$2.json"
