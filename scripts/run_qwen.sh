#!/usr/bin/env bash
# Qwen3-VL ek deneyi: smoke -> pilot -> (parse kapısı) -> test -> değerlendirme. Kesilirse tekrar çalıştır.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source .venv/bin/activate
export PYTHONPATH="$PWD/.qwen_deps"   # torchvision yalnız Qwen için; ortak ortam değişmez
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" TOKENIZERS_PARALLELISM=false
P=results/predictions

echo "[$(date +%H:%M:%S)] == smoke =="
python -m experiments.run_qwen --split pilot --limit 3 --runs B0-qwen B2-oracle-qwen --out-dir $P/pilot_qwen_smoke

echo "[$(date +%H:%M:%S)] == pilot =="
python -m experiments.run_qwen --split pilot
python -m src.evaluation.run_evaluation --records "$P/pilot_qwen/*.jsonl" --reference results/geometry/pilot/oracle.json \
  --geometry hough=results/large_pilot/geometry/hough.json corrupted=results/geometry/pilot/corrupted.json \
  --out results/metrics/pilot_qwen

# Kapı: pilotta ayrıştırma hatası %5'i geçerse test çalıştırılmaz.
python - <<'PY'
import glob, json, sys
last = {}
for f in glob.glob("results/predictions/pilot_qwen/*.jsonl"):
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        last[(r["run_id"], r["image_id"], r["question_type"])] = r["parse_status"]
bad = sum(v != "ok" for v in last.values())
print(f"Pilot parse hatası: {bad}/{len(last)}")
sys.exit(3 if bad > 0.05 * len(last) else 0)
PY

echo "[$(date +%H:%M:%S)] == test =="
python -m experiments.run_qwen --split test
python -m experiments.run_qwen --split test --retry-failed-only
python -m src.evaluation.run_evaluation --records "$P/test_qwen/*.jsonl" --reference data/annotations/annotations.json \
  --geometry hough=results/final_detector/test/large_arc.json corrupted=results/geometry/corrupted.json \
  --out results/metrics/test_qwen
python -m src.evaluation.report_figures --tables results/metrics/test_qwen --out results/figures_vlm/qwen
echo "[$(date +%H:%M:%S)] Bitti (qwen)"
