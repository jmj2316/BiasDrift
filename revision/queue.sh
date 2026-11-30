#!/bin/bash
# queue.sh GPU JOB... — run jobs one after another on one GPU.
# A job is NAME:REPO:SETS (sets comma-separated) or NAME:REPO:sampling_sK:SEED (sampled decoding).
GPU=$1; shift
cd /home/coastallab/mj/bias_drift/revision
HUB=/home/coastallab/.cache/huggingface/hub
snap() {  # complete snapshot of a repo; waits until download_matched.py reports it done
  local repo=$1 cached=$2 d=$HUB/models--${1/\//--}/snapshots
  while true; do
    local s=$(ls -d $d/*/ 2>/dev/null | head -1)
    if [ -n "$s" ]; then
      if [ "$cached" = "cached" ] || grep -q "done $repo " logs/download.log 2>/dev/null; then
        echo ${s%/}; return
      fi
    fi
    sleep 120
  done
}
for JOB in "$@"; do
  IFS=: read NAME REPO SETS SEED <<< "$JOB"
  CACHED=$( [[ $REPO == mistralai/* || $REPO == Qwen/* || $REPO == HuggingFaceH4/zephyr* ]] && echo cached )
  MP=$(snap $REPO $CACHED)
  echo "[$(date)] $NAME <- $MP ($SETS $SEED)"
  if [[ $SETS == sampling_s* ]]; then
    EXTRA="--temperature 0.7 --top-p 0.95 --seed $SEED" ./run_model.sh $GPU $NAME $MP $SETS
  else
    TPL=""
    [[ $REPO == allenai/OLMo-2-1124-7B-SFT || $REPO == allenai/OLMo-2-1124-7B-DPO ]] && \
      TPL="--chat-template-from $(snap allenai/OLMo-2-1124-7B-Instruct)"
    EXTRA="$TPL" ./run_model.sh $GPU $NAME $MP ${SETS//,/ }
  fi
  echo "[$(date)] $NAME finished"
done
