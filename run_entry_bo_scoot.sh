#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if (( $# < 8 )); then
    echo "Usage: $0 MODEL_PATH MODEL_NAME DATASET_PATH DATASET_NAME QPS REQUESTS GPU_NUM GPU_TYPE [CONFIG]" >&2
    exit 2
fi
exec python bo_scoot.py --model_path "$1" --model "$2" \
    --dataset_path "$3" --dataset_name "$4" --request_rate "$5" \
    --num_requests "$6" --total_resource "${7}${8}_mobo" \
    --config "${9:-tuner_conf/runtime.json}" --bo_loop 30 --exp_num 1 --num_obj 3
