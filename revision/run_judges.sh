#!/bin/bash
# run_judges.sh GPU JUDGE FILES... — decision-lean coding of Study 2 replies
# JUDGE = qwen14b (all replies) | llama8b (10% sample, second judge)
set -e
GPU=$1; J=$2; shift 2
cd /home/coastallab/mj/bias_drift/revision
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GPU VLLM_WORKER_MULTIPROC_METHOD=spawn
export LD_PRELOAD=/home/coastallab/.conda/envs/mj2/lib/python3.10/site-packages/nvidia/nvjitlink/lib/libnvJitLink.so.12
HUB=/home/coastallab/.cache/huggingface/hub
case $J in
  qwen14b) M=$(ls -d $HUB/models--Qwen--Qwen2.5-14B-Instruct/snapshots/*/); S=1.0 ;;
  llama8b) M=$(ls -d $HUB/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/*/); S=0.1 ;;
esac
/home/coastallab/.conda/envs/mj2/bin/python judge_v2.py --judge $M --judge-name $J --sample $S \
    --out-dir judge_v2 --input "$@"
