#!/usr/bin/env bash
# Colab v3 tam hat (İngilizce yer tutuculu JSON promptlar, llava-1.5-13b-hf 4bit NF4):
#   ./scripts/colab_run.sh --smoke-only   -> 3 pilot görüntüde B0-v3 + B2-oracle-v3 (hızlı doğrulama)
#   ./scripts/colab_run.sh --pilot-only   -> smoke + tam pilot_v3 (14 koşul) + pilot değerlendirme
#   ./scripts/colab_run.sh                -> smoke + pilot_v3 + test_v3 Grup A-D + audit + değerlendirme
set -uo pipefail
MODE="all"
if [[ "${1:-}" == "--smoke-only" ]]; then
  MODE="smoke"
elif [[ "${1:-}" == "--pilot-only" ]]; then
  MODE="pilot"
fi

export MODEL_ID="${MODEL_ID:-llava-hf/llava-1.5-13b-hf}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
nvidia-smi
pip install -q -r requirements.txt || exit 1
python -m pytest -q || echo "UYARI: testler gecmedi"

R=results/predictions
COMMON="--backend hf_llava --model-id $MODEL_ID --device cuda --quantization 4bit"

python -m experiments.experiment_runner --split pilot --runs B0-v3 B2-oracle-v3 --limit 3 $COMMON --out-dir $R/pilot_v3_smoke || exit 1
if [[ "$MODE" == "smoke" ]]; then
  echo "=== Smoke v3 özet (count / location / size) ==="
  python -c '
import json, glob
for p in sorted(glob.glob("results/predictions/pilot_v3_smoke/*.jsonl")):
    print("---", p)
    for line in open(p):
        r = json.loads(line)
        if r["question_type"] != "morphology":
            print(r["image_id"], r["question_type"], r["parse_status"], r["parsed_response"])
'
  exit 0
fi

python -m experiments.experiment_runner --split pilot $COMMON --out-dir $R/pilot_v3 || exit 1
python -m experiments.experiment_runner --split pilot --out-dir $R/pilot_v3 --audit-only
python -m src.evaluation.run_evaluation --records "$R/pilot_v3/*.jsonl" --reference results/geometry/pilot/oracle.json \
  --geometry hough=results/geometry/pilot/hough.json corrupted=results/geometry/pilot/corrupted.json --out results/metrics/pilot_v3

if [[ "$MODE" == "pilot" ]]; then
  echo "Pilot v3 tamamlandi. Sonuclari results/metrics/pilot_v3/summary.csv dosyasindan kontrol edin."
  exit 0
fi

for G in "B0-v3 B1-oracle-v3 B1-hough-v3 B1-corrupted-v3" "B2-oracle-v3 B2-hough-v3 B2-corrupted-v3" \
         "B3-oracle-v3 B3-hough-v3 B3-corrupted-v3" "B3-T-hough-v3 K2-oracle-v3 K2-hough-v3 K2-corrupted-v3"; do
  python -m experiments.experiment_runner --split test --runs $G $COMMON --out-dir $R/test_v3 || exit 1
done
python -m experiments.experiment_runner --split test --out-dir $R/test_v3 --audit-only
python -m src.evaluation.run_evaluation --records "$R/test_v3/*.jsonl" --reference data/annotations/annotations.json \
  --geometry hough=results/geometry/hough.json corrupted=results/geometry/corrupted.json --out results/metrics/test_v3
python -m src.evaluation.report_figures --metrics results/metrics/test_v3 --out results/figures_vlm/v3
