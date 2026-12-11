#!/usr/bin/env bash
# RTX 5090 (yerel Linux/WSL2) tam v3 hattı: Colab ve Drive gerektirmez.
# llava-hf/llava-1.5-13b-hf, 4bit NF4, prompt v3.0. Ayarlar configs/ altında sabittir; değiştirme.
#
# Kullanım:
#   bash scripts/run_5090.sh --setup        .venv kurar (torch cu128 + requirements), sonra durur
#   bash scripts/run_5090.sh --check        yalnızca ortam denetimi (GPU, torch, bitsandbytes, testler)
#   bash scripts/run_5090.sh --smoke-only   denetim + 3 görüntüde B0-v3 ve B2-oracle-v3
#   bash scripts/run_5090.sh --pilot-only   denetim + smoke + pilot_v3 (560 soru) + pilot değerlendirme
#   bash scripts/run_5090.sh --test-only    pilot_v3 bitmiş olmalı: test_v3 Grup A-D + denetim + değerlendirme
#   bash scripts/run_5090.sh                her şey: smoke + pilot_v3 + test_v3 + denetim + değerlendirme + grafik
#
# Her adım checkpoint'lidir (--resume varsayılan): kesilirse AYNI komutu tekrar çalıştır.
# Ortam değişkenleri (hepsi isteğe bağlı):
#   MODEL_ID          varsayılan llava-hf/llava-1.5-13b-hf (yerel klasör de olabilir)
#   TORCH_INDEX_URL   varsayılan https://download.pytorch.org/whl/cu128 (Blackwell/sm_120 için)
#   ALLOW_OTHER_GPU=1 GPU adında "5090" geçmese de devam et (protokol: tüm koşular aynı GPU)
#   SKIP_TESTS=1      pytest'i atla
#   SKIP_GPU_CHECK=1  GPU/bitsandbytes denetimini atla (yalnızca betik öz-sınaması için)
#   COMMON_ARGS       runner'a verilen model bayrakları (öz-sınama için "--backend mock")
#   PRED_ROOT         tahmin kök klasörü (varsayılan results/predictions)
#   METRICS_ROOT      metrik kök klasörü (varsayılan results/metrics)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

MODE="all"
case "${1:-}" in
  --setup) MODE="setup" ;;
  --check) MODE="check" ;;
  --smoke-only) MODE="smoke" ;;
  --pilot-only) MODE="pilot" ;;
  --test-only) MODE="test" ;;
  "") MODE="all" ;;
  *) echo "Bilinmeyen seçenek: $1 (bkz. dosyanın başı)"; exit 2 ;;
esac

MODEL_ID="${MODEL_ID:-llava-hf/llava-1.5-13b-hf}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
PRED_ROOT="${PRED_ROOT:-results/predictions}"
METRICS_ROOT="${METRICS_ROOT:-results/metrics}"
COMMON_ARGS="${COMMON_ARGS:---backend hf_llava --model-id $MODEL_ID --device cuda --quantization 4bit}"
LOG_DIR="results/logs/5090"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d-%H%M%S)"
RUN_LOG="$LOG_DIR/run_$STAMP.log"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$RUN_LOG"; }
die() { log "HATA: $*"; exit 1; }

# ---------------------------------------------------------------- kurulum
setup_venv() {
  command -v python3 >/dev/null || die "python3 yok"
  [[ -d .venv ]] || python3 -m venv .venv || die "venv oluşturulamadı"
  # shellcheck disable=SC1091
  source .venv/bin/activate
  python -m pip install -q --upgrade pip || die "pip güncellenemedi"
  # Blackwell (RTX 5090, sm_120) için CUDA 12.8 derlemeli torch gerekir.
  python -m pip install -q torch --index-url "$TORCH_INDEX_URL" || die "torch kurulamadı ($TORCH_INDEX_URL)"
  python -m pip install -q -r requirements.txt || die "requirements kurulamadı"
  python -m pip install -q -U "bitsandbytes>=0.45" || die "bitsandbytes kurulamadı"
  log "Kurulum tamam. Şimdi: bash scripts/run_5090.sh --check"
}

if [[ "$MODE" == "setup" ]]; then setup_venv; exit 0; fi
if [[ -d .venv && -z "${VIRTUAL_ENV:-}" ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

# ---------------------------------------------------------------- denetim
check_environment() {
  log "== Ortam denetimi =="
  log "python: $(python --version 2>&1) | commit: $(git rev-parse --short HEAD 2>/dev/null) | dal: $(git rev-parse --abbrev-ref HEAD 2>/dev/null)"
  grep -q 'prompt_version: "v3.0"' configs/experiments.yaml || die "configs/experiments.yaml prompt_version v3.0 değil"
  if [[ "${SKIP_GPU_CHECK:-0}" != "1" ]]; then
    nvidia-smi 2>&1 | tee -a "$LOG_DIR/env_$STAMP.txt" | head -15
    python - <<'PY' || die "GPU/torch/bitsandbytes denetimi başarısız (bkz. docs/RTX5090_GUIDE.md, Sorun giderme)"
import sys
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
if not torch.cuda.is_available():
    sys.exit("CUDA yok: torch CUDA sürümü kurulu mu? (bash scripts/run_5090.sh --setup)")
name = torch.cuda.get_device_name(0)
major, minor = torch.cuda.get_device_capability(0)
free, total = torch.cuda.mem_get_info()
print(f"GPU: {name} | sm_{major}{minor} | boş {free/2**30:.1f} / {total/2**30:.1f} GiB")
if free < 12 * 2**30:
    sys.exit("Boş VRAM 12 GiB altında; başka işlemleri kapat")
arch = f"sm_{major}{minor}"
if arch not in torch.cuda.get_arch_list() and (major, minor) >= (12, 0):
    sys.exit(f"torch bu GPU mimarisini ({arch}) desteklemiyor; cu128 torch kur")
import bitsandbytes as bnb
print("bitsandbytes", bnb.__version__)
layer = bnb.nn.Linear4bit(64, 64, quant_type="nf4", compute_dtype=torch.float16).cuda()
out = layer(torch.randn(2, 64, dtype=torch.float16, device="cuda"))
assert out.shape == (2, 64), "4bit ileri geçiş başarısız"
print("4bit NF4 ileri geçiş: ok")
import os
if "5090" not in name and os.environ.get("ALLOW_OTHER_GPU") != "1":
    sys.exit(f"GPU '{name}' RTX 5090 değil. Protokol tüm koşuların aynı GPU'da olmasını ister. "
             "Bilerek devam için ALLOW_OTHER_GPU=1")
PY
  fi
  if [[ "${SKIP_TESTS:-0}" != "1" ]]; then
    python -m pytest -q 2>&1 | tail -3 | tee -a "$RUN_LOG"
    [[ "${PIPESTATUS[0]}" -eq 0 ]] || die "pytest geçmedi (beklenen: tüm testler geçer, şu an 81 passed). Atlamak için SKIP_TESTS=1"
  fi
  log "Ortam denetimi tamam."
}

# ---------------------------------------------------------------- yardımcılar
WATCH_PID=""
start_watch() {  # $1 = izlenen klasör: her 60 sn'de dosya başına satır sayısı
  ( while true; do
      sleep 60
      printf '[%s] ilerleme (%s): ' "$(date +%H:%M:%S)" "$1"
      for f in "$1"/*-v3.jsonl; do [[ -f "$f" ]] && printf '%s=%s ' "$(basename "$f" .jsonl)" "$(wc -l < "$f" | tr -d ' ')"; done
      echo
    done ) &
  WATCH_PID=$!
  disown "$WATCH_PID" 2>/dev/null
}
stop_watch() { [[ -n "$WATCH_PID" ]] && kill "$WATCH_PID" 2>/dev/null; WATCH_PID=""; return 0; }
trap stop_watch EXIT

run_runner() {  # runner'ı çalıştırır, çıktıyı günlüğe de yazar, çıkış kodunu döndürür
  python -m experiments.experiment_runner "$@" 2>&1 | tee -a "$RUN_LOG"
  return "${PIPESTATUS[0]}"
}

run_group() {  # $1=split $2=çıktı klasörü, kalanı: koşul adları
  local split="$1" out="$2"; shift 2
  log "== $split | $* =="
  mkdir -p "$out"
  start_watch "$out"
  # shellcheck disable=SC2086
  run_runner --split "$split" --runs "$@" $COMMON_ARGS --out-dir "$out"
  local rc=$?
  stop_watch
  [[ $rc -eq 0 ]] || die "runner hata verdi (kod $rc). Aynı komutu tekrar çalıştır: kaldığı yerden devam eder."
}

smoke() {
  log "== Smoke v3 (3 görüntü, B0-v3 + B2-oracle-v3) =="
  local out="$PRED_ROOT/pilot_v3_smoke_5090"
  # shellcheck disable=SC2086
  run_runner --split pilot --runs B0-v3 B2-oracle-v3 --limit 3 $COMMON_ARGS --out-dir "$out" \
    || die "smoke başarısız"
  python - "$out" <<'PY' | tee -a "$RUN_LOG"
import glob, json, sys
rows = []
for path in sorted(glob.glob(sys.argv[1] + "/*.jsonl")):
    for line in open(path, encoding="utf-8"):
        rows.append(json.loads(line))
bad = [r for r in rows if r["parse_status"] != "ok"]
print(f"Smoke: {len(rows)} kayıt, parse ok={len(rows) - len(bad)}, hata={len(bad)}")
for arm in ("B0-v3", "B2-oracle-v3"):
    counts = [r["parsed_response"] for r in rows
              if r["run_id"] == arm and r["question_type"] == "count"]
    print(f"  {arm} count yanıtları: {counts}")
print("  Not: T4 smoke'ta B0-v3 count her görüntüde 10 çıkmıştı; burada farklıysa not et.")
PY
}

audit() {  # $1=split $2=çıktı klasörü; eksik/hatalı koşul varsa tamamlamayı dener
  local split="$1" out="$2"
  local tmp="$LOG_DIR/audit_${split}_$STAMP.txt"
  python -m experiments.experiment_runner --split "$split" --out-dir "$out" --audit-only 2>&1 | tee "$tmp" | tee -a "$RUN_LOG"
  local pending
  pending="$(python - "$tmp" <<'PY'
import re, sys
for line in open(sys.argv[1], encoding="utf-8"):
    m = re.match(r"\s*(\S+)\s*\|\s*(\d+)/\s*(\d+)\s*\|\s*ok=(\d+) fail=(\d+) missing=(\d+)", line)
    if m and (int(m.group(6)) > 0 or int(m.group(5)) > 0 or m.group(2) != m.group(3)):
        print(m.group(1))
PY
)"
  if [[ -n "$pending" ]]; then
    log "Eksik/hatalı koşullar yeniden deneniyor: $(echo $pending | tr '\n' ' ')"
    # shellcheck disable=SC2086
    run_runner --split "$split" --runs $pending $COMMON_ARGS --out-dir "$out" || log "UYARI: resume hata verdi"
    # shellcheck disable=SC2086
    run_runner --split "$split" --runs $pending --retry-failed-only $COMMON_ARGS --out-dir "$out" || log "UYARI: retry hata verdi"
    python -m experiments.experiment_runner --split "$split" --out-dir "$out" --audit-only 2>&1 | tee -a "$RUN_LOG"
  fi
}

evaluate_pilot() {
  log "== Pilot v3 denetim + değerlendirme =="
  audit pilot "$PRED_ROOT/pilot_v3"
  python -m src.evaluation.run_evaluation --records "$PRED_ROOT/pilot_v3/*.jsonl" \
    --reference results/geometry/pilot/oracle.json \
    --geometry hough=results/geometry/pilot/hough.json corrupted=results/geometry/pilot/corrupted.json \
    --out "$METRICS_ROOT/pilot_v3" 2>&1 | tee -a "$RUN_LOG"
  log "Pilot özeti: $METRICS_ROOT/pilot_v3/summary.csv (parse hataları: n_parse_failed sütunu)"
}

run_pilot() {
  log "== Pilot v3 (10 görüntü x 14 koşul = 560 soru) =="
  mkdir -p "$PRED_ROOT/pilot_v3"
  start_watch "$PRED_ROOT/pilot_v3"
  # shellcheck disable=SC2086
  run_runner --split pilot $COMMON_ARGS --out-dir "$PRED_ROOT/pilot_v3"
  local rc=$?
  stop_watch
  [[ $rc -eq 0 ]] || die "pilot runner hata verdi (kod $rc); aynı komutu tekrar çalıştır"
  evaluate_pilot
}

run_test() {
  local out="$PRED_ROOT/test_v3"
  log "== test_v3 (150 görüntü x 14 koşul = 8.400 soru) =="
  run_group test "$out" B0-v3 B1-oracle-v3 B1-hough-v3 B1-corrupted-v3
  run_group test "$out" B2-oracle-v3 B2-hough-v3 B2-corrupted-v3
  run_group test "$out" B3-oracle-v3 B3-hough-v3 B3-corrupted-v3
  run_group test "$out" B3-T-hough-v3 K2-oracle-v3 K2-hough-v3 K2-corrupted-v3
  audit test "$out"
  python -m src.evaluation.run_evaluation --records "$out/*.jsonl" \
    --reference data/annotations/annotations.json \
    --geometry hough=results/geometry/hough.json corrupted=results/geometry/corrupted.json \
    --out "$METRICS_ROOT/test_v3" 2>&1 | tee -a "$RUN_LOG"
  python -m src.evaluation.report_figures --tables "$METRICS_ROOT/test_v3" \
    --out results/figures_vlm/v3 2>&1 | tee -a "$RUN_LOG"
  log "test_v3 bitti: $METRICS_ROOT/test_v3/summary.csv, confirmatory_tests.csv; grafikler results/figures_vlm/v3"
}

# ---------------------------------------------------------------- akış
check_environment
[[ "$MODE" == "check" ]] && exit 0
case "$MODE" in
  smoke) smoke ;;
  pilot) smoke; run_pilot ;;
  test)  run_test ;;
  all)   smoke; run_pilot; run_test ;;
esac
log "Bitti ($MODE). Günlük: $RUN_LOG"
