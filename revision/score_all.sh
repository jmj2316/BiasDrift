#!/bin/bash
# score_all.sh — score every complete results_v2 file that has no up-to-date score (CPU), parse decisions
cd /home/coastallab/mj/bias_drift/revision
declare -A N=([main]=19008 [baselines]=1056 [paraphrase]=8640 [sampling_s1]=8640 [sampling_s2]=8640 [sampling_s3]=8640)
todo=()
for f in results_v2/*.jsonl; do
  b=$(basename $f .jsonl); set=${b%_*}; [[ $b == *_olmo2_* || $b == *_zephyr_sft ]] && set=${b%%_olmo2_*} && [[ $b == *_zephyr_sft ]] && set=${b%_zephyr_sft}
  need=${N[$set]}; [ -z "$need" ] && continue
  [ $(wc -l < $f) -ge $need ] || continue
  s=scores_v2/$b.csv
  if [ ! -f $s ] || [ $f -nt $s ]; then todo+=($f); fi
done
echo "to score: ${todo[@]}"
[ ${#todo[@]} -gt 0 ] && CUDA_VISIBLE_DEVICES=${GPU:-0} LD_LIBRARY_PATH=/home/coastallab/.conda/envs/mj2/lib OMP_NUM_THREADS=24 HF_HUB_OFFLINE=1 \
  /home/coastallab/.conda/envs/mj2/bin/python score_v2.py --device ${DEVICE:-cpu} --out-dir scores_v2 --input "${todo[@]}" 2>&1 | grep replies
/usr/local/anaconda3/2024.10/bin/python parse_decisions.py "${todo[@]}" 2>/dev/null || true
