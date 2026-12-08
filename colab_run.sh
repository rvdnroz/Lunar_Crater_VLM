#!/usr/bin/env bash
# Colab v2 tam hat (İngilizce promptlar, llava-1.5-13b-hf 4bit NF4):
#   ./colab_run.sh --pilot-only   -> sadece smoke + pilot_v2 + pilot değerlendirme
#   ./colab_run.sh                -> smoke + pilot_v2 + test_v2 Grup A-D + audit + değerlendirme
set -uo pipefail
PILOT_ONLY=0
if [[ "${1:-}" == "--pilot-only" ]]; then
  PILOT_ONLY=1
fi

export MODEL_ID="${MODEL_ID:-llava-hf/llava-1.5-13b-hf}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
nvidia-smi
pip install -q -r requirements.txt || exit 1
python -m pytest -q || echo "UYARI: testler gecmedi"

R=results/predictions
COMMON="--backend hf_llava --model-id $MODEL_ID --device cuda --quantization 4bit"

python -m experiments.experiment_runner --split pilot --runs B0-v2 --limit 1 $COMMON --out-dir $R/pilot_v2_smoke || exit 1
python -m experiments.experiment_runner --split pilot $COMMON --out-dir $R/pilot_v2 || exit 1
python -m experiments.experiment_runner --split pilot --out-dir $R/pilot_v2 --audit-only
python -m src.evaluation.run_evaluation --records "$R/pilot_v2/*.jsonl" --reference results/geometry/pilot/oracle.json \
  --geometry hough=results/geometry/pilot/hough.json corrupted=results/geometry/pilot/corrupted.json --out results/metrics/pilot_v2

if [[ "$PILOT_ONLY" -eq 1 ]]; then
  echo "Pilot v2 tamamlandi. Parse hata oranlarini results/metrics/pilot_v2/summary.csv dosyasindan kontrol edin."
  exit 0
fi

for G in "B0-v2 B1-oracle-v2 B1-hough-v2 B1-corrupted-v2" "B2-oracle-v2 B2-hough-v2 B2-corrupted-v2" \
         "B3-oracle-v2 B3-hough-v2 B3-corrupted-v2" "B3-T-hough-v2 K2-oracle-v2 K2-hough-v2 K2-corrupted-v2"; do
  python -m experiments.experiment_runner --split test --runs $G $COMMON --out-dir $R/test_v2 || exit 1
done
python -m experiments.experiment_runner --split test --out-dir $R/test_v2 --audit-only
python -m src.evaluation.run_evaluation --records "$R/test_v2/*.jsonl" --reference data/annotations/annotations.json \
  --geometry hough=results/geometry/hough.json corrupted=results/geometry/corrupted.json --out results/metrics/test_v2
python -m src.evaluation.report_figures --metrics results/metrics/test_v2 --out results/figures_vlm_v2
