#!/bin/bash
# run_model.sh GPU MODEL_NAME MODEL_PATH SET_NAMES... — greedy runs of the given sets for one model
set -e
GPU=$1; NAME=$2; MPATH=$3; shift 3
cd /home/coastallab/mj/bias_drift/revision
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GPU VLLM_WORKER_MULTIPROC_METHOD=spawn
export LD_PRELOAD=/home/coastallab/.conda/envs/mj2/lib/python3.10/site-packages/nvidia/nvjitlink/lib/libnvJitLink.so.12
SETS=(); OUTS=()
for S in "$@"; do SETS+=(sets/$S.jsonl); OUTS+=(results_v2/${S}_${NAME}.jsonl); done
/home/coastallab/.conda/envs/mj2/bin/python run_v2.py --model $MPATH --model-name $NAME \
    --set "${SETS[@]}" --output "${OUTS[@]}" ${EXTRA}
