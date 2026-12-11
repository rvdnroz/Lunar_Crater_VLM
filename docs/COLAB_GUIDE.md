# Google Colab Çalıştırma Rehberi (Öğrenci 3 — VLM v3 / `llava-1.5-13b-hf`)

Bu belge, **Lunar Crater VLM** projesinin Öğrenci 3 (VLM çıkarımı ve 14 deney koşulu) hattını Google Colab GPU ortamında kesintisiz, tekrarlanabilir ve bilimsel protokole (`docs/EXPERIMENT_PROTOCOL.md`) tam uyumlu şekilde çalıştırmak için hazırlanmıştır. Hem doğrudan kullanıcı hem de Colab üzerinde görev yürüten bir yapay zekâ ajanı (ör. Claude) bu adımları sırasıyla uygulayabilir.

> **v3 Güncellemesi (Neden v3?):**
> - **v1 → v2:** İngilizce sıkı JSON promptlarla `parse_failure_rate` %80–100'den **%0,0'a** düştü (523/523 `ok`).
> - **v2 → v3:** Ancak v2 promptlarında somut örnek sayılar (`{"count": 5}` ve `{"x": 0.25, "y": 0.42, "r": 0.08}`) verildiği için `llava-1.5-13b-hf` bu örnek sayıları aynen kopyaladı (tüm görüntülerde `count=5`, birçok görüntüde `0.25, 0.42, 0.08`).
> - **v3 (`prompt_version: "v3.0"`):** Tüm somut örnek sayılar kaldırılıp yerine tip yer tutucuları (`{"count": <integer>}`, `{"craters": [{"x": <float>, "y": <float>, "r": <float>}]}`) konuldu.
> - Eski `v1` ve `v2` çıktıları korunur; tüm yeni koşular **`pilot_v3`** ve **`test_v3`** klasörlerine ve **`*-v3`** koşu kimlikleriyle yazılır.

---

## 0. Kritik Kurallar (Başlamadan Önce Oku)

1. **Donanım ve nicemleme sabitliği:** 14 nihai çalıştırmanın tamamı **aynı GPU sınıfında** (ör. hepsi `L4` veya hepsi `T4 15–16 GB` + `4bit` NF4) ve aynı paket sürümleriyle koşulmalıdır. Farklı kolları farklı nicemlemelerle çalıştırma.
2. **Çıktıları kalıcı alana yaz:** Colab yerel diski oturum kapandığında silinir. `colabx` kullanıyorsan proje içindeki `results/predictions/pilot_v3` ve `results/predictions/test_v3` dizinlerini; Google Drive kullanıyorsan Drive yollarını kullan.
3. **Checkpoint / Resume:** `experiments/experiment_runner.py` her soruyu anında satır satır (`append-only` + `fsync`) yazar. Oturum kopsa bile aynı komutu yeniden çalıştırmak (varsayılan `--resume`) kaldığı sorudan devam eder.
4. **İki aşamalı doğrulama kapısı (K8):**
   - **Kapı 1 (`--smoke-only`):** 3 pilot görüntüde `B0-v3` + `B2-oracle-v3` çalıştır. Modelin artık `5` veya `0.25, 0.42, 0.08` kopyalamadığını, farklı görüntülerde farklı gerçek sayılar ürettiğini ve `parse_status == "ok"` kaldığını kontrol et.
   - **Kapı 2 (`--pilot-only`):** 10 pilot görüntü × 14 koşul (`pilot_v3`, 560 soru) çalıştırıp `results/metrics/pilot_v3/summary.csv` özetini raporla. **Kullanıcı onayı olmadan `test_v3`'e geçme.**
5. **Sabit üretim ayarları:** `configs/model.yaml` içindeki `do_sample: false`, `temperature: 0.0` ve `retry_on_parse_failure: 1` ayarlarını değiştirme.
6. **Eski v1/v2 dosyalarına dokunma:** `results/predictions/pilot*` ve `results/predictions/test` altındaki eski v1/v2 ham kayıtlarını silme veya üzerine yazma.

---

## 1. Hızlı Tek-Komut Çalıştırma (`scripts/colab_run.sh` — Önerilen)

`colabx` veya yerel Colab proje klasöründeysen tüm hat tek betikle üç kademede çalışır:

### Aşama 1 — Mini Smoke Doğrulaması (~2 dk, 3 görüntü × 2 koşul = 24 soru)
```bash
bash colab_run.sh --smoke-only
```
Bu komut `results/predictions/pilot_v3_smoke/` altında `B0-v3` ve `B2-oracle-v3` çalıştırıp `count`, `location`, `size` ayrıştırılmış yanıtlarını ekrana basar.
* **Kontrol:** `parse_status == "ok"` olmalı ve `count` değerleri görüntüler/koşullar arasında **sabit bir sayıya (ör. 5) takılmamalı**, `B2-oracle-v3` verilen aday sayısına duyarlı olmalıdır.

### Aşama 2 — Tam Pilot v3 (10 görüntü × 14 koşul = 560 soru)
```bash
bash colab_run.sh --pilot-only
```
Bittiğinde `results/metrics/pilot_v3/summary.csv` ve `--audit-only` çıktısını kullanıcıya raporla.

### Aşama 3 — Nihai Test v3 (150 görüntü × 14 koşul = 8.400 soru + Değerlendirme + Grafikler)
Kullanıcı onayından sonra:
```bash
bash colab_run.sh
```
(`pilot_v3` zaten tamamlandığı için `--resume` ile atlanır; doğrudan `test_v3` Grup A → B → C → D, `--audit-only`, `run_evaluation.py` ve `report_figures.py` çalışır.)

---

## 2. Adım Adım Çalıştırma (Google Drive Kullanılıyorsa)

```bash
export MODEL_ID="llava-hf/llava-1.5-13b-hf"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export BASE="/content/drive/MyDrive/lunar_crater_vlm/results"
mkdir -p "$BASE"/predictions/{pilot_v3_smoke,pilot_v3,test_v3} "$BASE"/metrics/{pilot_v3,test_v3} "$BASE"/figures_vlm_v3
```

### 2.1 Smoke v3 (`B0-v3`, `B2-oracle-v3`, 3 görüntü)
```bash
python -m experiments.experiment_runner \
  --split pilot --runs B0-v3 B2-oracle-v3 --limit 3 \
  --backend hf_llava --model-id "$MODEL_ID" --device cuda --quantization 4bit \
  --out-dir "$BASE/predictions/pilot_v3_smoke"
```

### 2.2 Pilot v3 (10 görüntü × 14 koşul = 560 soru)
```bash
python -m experiments.experiment_runner \
  --split pilot --backend hf_llava --model-id "$MODEL_ID" --device cuda --quantization 4bit \
  --out-dir "$BASE/predictions/pilot_v3"

python -m experiments.experiment_runner --split pilot --out-dir "$BASE/predictions/pilot_v3" --audit-only

python -m src.evaluation.run_evaluation \
  --records "$BASE/predictions/pilot_v3/*.jsonl" \
  --reference results/geometry/pilot/oracle.json \
  --geometry hough=results/geometry/pilot/hough.json corrupted=results/geometry/pilot/corrupted.json \
  --out "$BASE/metrics/pilot_v3"
```

### 2.3 Nihai Test v3 (4 Grup, toplam 8.400 soru)
```bash
# Grup A — B0 ve B1 (2.400 soru)
python -m experiments.experiment_runner --split test \
  --runs B0-v3 B1-oracle-v3 B1-hough-v3 B1-corrupted-v3 \
  --backend hf_llava --model-id "$MODEL_ID" --device cuda --quantization 4bit \
  --out-dir "$BASE/predictions/test_v3"

# Grup B — B2 (1.800 soru)
python -m experiments.experiment_runner --split test \
  --runs B2-oracle-v3 B2-hough-v3 B2-corrupted-v3 \
  --backend hf_llava --model-id "$MODEL_ID" --device cuda --quantization 4bit \
  --out-dir "$BASE/predictions/test_v3"

# Grup C — B3 (1.800 soru)
python -m experiments.experiment_runner --split test \
  --runs B3-oracle-v3 B3-hough-v3 B3-corrupted-v3 \
  --backend hf_llava --model-id "$MODEL_ID" --device cuda --quantization 4bit \
  --out-dir "$BASE/predictions/test_v3"

# Grup D — B3-T ve K2 (2.400 soru)
python -m experiments.experiment_runner --split test \
  --runs B3-T-hough-v3 K2-oracle-v3 K2-hough-v3 K2-corrupted-v3 \
  --backend hf_llava --model-id "$MODEL_ID" --device cuda --quantization 4bit \
  --out-dir "$BASE/predictions/test_v3"
```

### 2.4 Bütünlük Denetimi, Nihai Değerlendirme ve Grafikler
```bash
python -m experiments.experiment_runner --split test --out-dir "$BASE/predictions/test_v3" --audit-only

python -m src.evaluation.run_evaluation \
  --records "$BASE/predictions/test_v3/*.jsonl" \
  --reference data/annotations/annotations.json \
  --geometry hough=results/geometry/hough.json corrupted=results/geometry/corrupted.json \
  --out "$BASE/metrics/test_v3"

python -m src.evaluation.report_figures \
  --metrics "$BASE/metrics/test_v3" \
  --out "$BASE/figures_vlm_v3"
```

---

## 3. Sorun Giderme

| Sorun | Çözüm |
|---|---|
| `CUDA out of memory` (OOM) | `--quantization 4bit` ve `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` kullan; hâlâ oluyorsa `configs/model.yaml` içinde `enable_cpu_offload: true` ve `max_memory_gpu_gib: 13.5` ayarla. |
| Colab oturumu ortada koptu | Ortamı tekrar bağla, aynı `experiment_runner` veya `scripts/colab_run.sh` komutunu olduğu gibi yeniden çalıştır (`--resume` varsayılan olarak açıktır). |
| K2 görüntüsüz hata verirse | `configs/model.yaml` içinde varsayılan olarak `k2_image_mode: "neutral_gray"` (224×224 nötr gri görüntü) ayarlıdır ve her satırda `k2_image_mode` alanı loglanır (M19/P05). |

---

## 4. Claude İçin Kısa Görev Kontrol Listesi (v3)

Colab ortamında Claude'a doğrudan şu sırayı takip ettirebilirsin:
1. Güncel `VLM` kodunu doğrula (`prompt_version == "v3.0"`), GPU türünü (`nvidia-smi`) raporla ve `python -m pytest -q` ile **80 passed** al.
2. Eski `v1` ve `v2` çıktı klasörlerine **dokunma**.
3. **Önce sadece Smoke v3 çalıştır:** `bash colab_run.sh --smoke-only` (3 görüntüde `B0-v3` + `B2-oracle-v3`). Ekrana basılan `count`, `location`, `size` değerlerini incele:
   - Eğer `parse_status` bozulmuşsa veya model hâlâ sabit bir sayı kopyalıyorsa **dur ve kullanıcıya raporla**.
   - Eğer `parse_status == "ok"` ve model görüntülere göre değişen gerçek sayılar üretiyorsa doğrudan Adım 4'e geç.
4. **Tam Pilot v3 çalıştır:** `bash colab_run.sh --pilot-only` (10 görüntü × 14 koşul = 560 soru).
5. `results/metrics/pilot_v3/summary.csv` (özellikle `n_parse_failed`, `count_mae`, `micro_f1`) ve `--audit-only` çıktısını kullanıcıya raporla, **onay bekle**.
6. Onay aldıktan sonra `bash colab_run.sh` ile `test_v3` (150 görüntü × 14 koşul = 8.400 soru), `--audit-only`, `results/metrics/test_v3` ve `results/figures_vlm/v3` çıktılarını tamamla.
