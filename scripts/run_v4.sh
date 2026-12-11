#!/usr/bin/env bash
# v4: yeni dedektör (large_arc) ile 5 Hough koşulu. Kesilirse aynı komutu tekrar çalıştır.
# Değişmeyen 9 koşul v3 kayıtlarından alınır (aynı GPU, model, prompt ve paketler).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
unset PYTHONPATH
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" TOKENIZERS_PARALLELISM=false
ARGS="--config configs/experiments_v4.yaml --backend hf_llava --model-id llava-hf/llava-1.5-13b-hf --device cuda --quantization 4bit"
P=results/predictions

degerlendir() {  # $1=split $2=referans $3=bozulmuş geometri $4=hough geometri
  local v3=()
  for r in B0 B1-oracle B1-corrupted B2-oracle B2-corrupted B3-oracle B3-corrupted K2-oracle K2-corrupted; do
    v3+=("$P/${1}_v3/$r-v3.jsonl")
  done
  python -m src.evaluation.run_evaluation --records "${v3[@]}" "$P/${1}_v4/*-v4.jsonl" \
    --reference "$2" --geometry "hough=$4" "corrupted=$3" --out "results/metrics/${1}_v4"
}

for split in pilot test; do
  echo "[$(date +%H:%M:%S)] == v4 $split =="
  python -m experiments.experiment_runner --split $split $ARGS
  python -m experiments.experiment_runner --split $split $ARGS --retry-failed-only
  python -m experiments.experiment_runner --split $split --config configs/experiments_v4.yaml --audit-only
  if [[ $split == pilot ]]; then
    degerlendir pilot results/geometry/pilot/oracle.json results/geometry/pilot/corrupted.json results/large_pilot/geometry/hough.json
  else
    degerlendir test data/annotations/annotations.json results/geometry/corrupted.json results/final_detector/test/large_arc.json
    python -m src.evaluation.report_figures --tables results/metrics/test_v4 --out results/figures_vlm/v4
  fi
done
echo "[$(date +%H:%M:%S)] Bitti (v4)"
