#!/usr/bin/env bash
# v3.1 (yarıda kesilen yanıtlar için hata düzeltmesi). Kesilirse aynı komutu tekrar çalıştır.
# Kullanım: bash scripts/run_v31.sh pilot | test
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
unset PYTHONPATH
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" TOKENIZERS_PARALLELISM=false
ASAMA="${1:?pilot veya test}"
[[ $ASAMA == pilot || $ASAMA == test ]] || { echo "pilot veya test yazın"; exit 2; }
ARGS="--config configs/experiments_v31.yaml --backend hf_llava --model-id llava-hf/llava-1.5-13b-hf --device cuda --quantization 4bit"

echo "[$(date +%H:%M:%S)] == v3.1 $ASAMA =="
python -m experiments.experiment_runner --split "$ASAMA" $ARGS
python -m experiments.experiment_runner --split "$ASAMA" $ARGS --retry-failed-only
python -m experiments.experiment_runner --split "$ASAMA" --config configs/experiments_v31.yaml --audit-only

if [[ $ASAMA == pilot ]]; then
  # Kapı: ayrıştırma >= %95 ve en yoğun pilot görüntüsünde B2-oracle listesi yarıda kesilmemiş.
  python - <<'PY'
import glob, json, sys
last = {}
for f in glob.glob("results/predictions/pilot_v31/*.jsonl"):
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        last[(r["run_id"], r["image_id"], r["question_type"])] = r
bad = sum(r["parse_status"] != "ok" for r in last.values())
ref = json.load(open("results/geometry/pilot/oracle.json", encoding="utf-8"))
ref = ref if isinstance(ref, list) else ref.get("records", list(ref.values()))
dense = max(ref, key=lambda r: r["crater_count"])
r = last[("B2-oracle-v31", dense["image_id"], "location")]
raw = r["raw_response"].strip().rstrip("`").strip()
tam = r["parse_status"] == "ok" and raw.endswith("}")
listed = raw.count('"x"')
print(f"Ayrıştırma hatası: {bad}/{len(last)} (sınır %5)")
print(f"En yoğun görüntü {dense['image_id']}: verilen {dense['crater_count']}, yazılan {listed}, liste tam={tam}")
sys.exit(0 if len(last) == 560 and bad <= 0.05 * len(last) and tam else 3)
PY
fi
echo "[$(date +%H:%M:%S)] Bitti (v3.1 $ASAMA)"
