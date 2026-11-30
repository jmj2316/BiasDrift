#!/bin/bash
# Study 1 re-run of Zephyr-7B-beta with the 512-token cap that Mistral and Qwen used
# (the original Zephyr run was capped at 256 tokens).
set -e
cd /home/coastallab/mj/bias_drift
Z=/home/coastallab/.cache/huggingface/hub/models--HuggingFaceH4--zephyr-7b-beta/snapshots/892b3d7a7b1cf10c7a701c60881cd93df615734c
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=${GPU:-0}
export LD_PRELOAD=/home/coastallab/.conda/envs/mj2/lib/python3.10/site-packages/nvidia/nvjitlink/lib/libnvJitLink.so.12
PY=/home/coastallab/.conda/envs/mj2/bin/python
$PY run_experiment_batch.py --model $Z --output results/study1_v2/zephyr_7b.jsonl --max-tokens 512 --temperature 0.0 --gpu-util 0.88
$PY run_baseline.py --model $Z --output results/study1_v2/baseline_zephyr_7b.jsonl --max-tokens 512 --temperature 0.0 --gpu-util 0.88
echo DONE
