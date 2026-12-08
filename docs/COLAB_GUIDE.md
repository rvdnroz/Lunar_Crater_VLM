# Google Colab Çalıştırma Rehberi (Öğrenci 3 — VLM v2 / `llava-1.5-13b-hf`)

Bu belge, **Lunar Crater VLM** projesinin Öğrenci 3 (VLM çıkarımı ve 14 deney koşulu) hattını Google Colab GPU ortamında kesintisiz, tekrarlanabilir ve bilimsel protokole (`docs/EXPERIMENT_PROTOCOL.md`) tam uyumlu şekilde çalıştırmak için hazırlanmıştır. Hem doğrudan kullanıcı hem de Colab üzerinde görev yürüten bir yapay zekâ ajanı (ör. Claude) bu adımları sırasıyla uygulayabilir.

> **v2 Güncellemesi (Neden v2?):**
> - v1 koşusunda Türkçe promptlar nedeniyle `llava-hf/llava-1.5-13b-hf` modeli özellikle `count` sorusunda Türkçe promptu tekrar edip 64 token sınırında kesildi (%80–100 `json_error`).
> - v2 (`prompt_version: "v2.0"`) ile tüm promptlar kısa, sıkı JSON isteyen **İngilizce** formata çevrildi, `count` için `max_new_tokens` 128'e çıkarıldı ve `model_version` etiketi `PROJECT_PLAN.md` §13 B-planına uygun olarak `llava-1.5-13b-hf-v1` yapıldı.
> - Eski `v1` çıktıları (`results/predictions/pilot`, `results/predictions/test`) korunur; tüm yeni koşular **`pilot_v2`** ve **`test_v2`** klasörlerine ve **`*-v2`** koşu kimlikleriyle yazılır.

---

## 0. Kritik Kurallar (Başlamadan Önce Oku)

1. **Donanım ve nicemleme sabitliği:** 14 nihai çalıştırmanın tamamı **aynı GPU sınıfında** (ör. hepsi `L4` veya hepsi `T4 15–16 GB` + `4bit` NF4) ve aynı paket sürümleriyle koşulmalıdır. Farklı kolları farklı nicemlemelerle çalıştırma.
2. **Çıktıları mutlaka Google Drive'a (veya colabx kalıcı klasörüne) yaz:** Colab yerel diski oturum kapandığında silinir. Tüm tahmin JSONL dosyalarını `--out-dir` ile kalıcı bir klasöre yönlendir (`pilot_v2` / `test_v2`).
3. **Checkpoint / Resume:** `experiments/experiment_runner.py` her soruyu anında satır satır (`append-only` + `fsync`) yazar. Oturum kopsa bile aynı komutu yeniden çalıştırmak (varsayılan `--resume`) kaldığı sorudan devam eder.
4. **Pilot v2 doğrulama kapısı (K8):** Önce yalnızca `pilot_v2` (10 görüntü × 14 koşul = 560 soru) çalıştırılıp `results/metrics/pilot_v2/summary.csv` içindeki `parse_failure_rate` değerlerinin düştüğü doğrulanmalıdır. **Pilot v2 onaylanmadan `test_v2`'ye geçme.** Test görüntülerine bakarak prompt veya dedektör ayarı değiştirme.
5. **Sabit üretim ayarları:** `configs/model.yaml` içindeki `do_sample: false`, `temperature: 0.0` ve `retry_on_parse_failure: 1` ayarlarını değiştirme.
6. **Eski v1 dosyalarına dokunma:** `results/predictions/pilot` ve `results/predictions/test` altındaki v1 ham kayıtlarını silme veya üzerine yazma.

---

## 1. Colab Runtime ve Google Drive Kurulumu

Colab menüsünden **Runtime → Change runtime type → L4 GPU** (veya **T4 / A100**) seç.

```python
from google.colab import drive
drive.mount("/content/drive")
```

GPU ve bellek durumunu doğrula:

```bash
!nvidia-smi
```

Kalıcı Drive klasörlerini oluştur (Drive kullanılıyorsa):

```bash
!mkdir -p /content/drive/MyDrive/lunar_crater_vlm/results/predictions/pilot_v2_smoke
!mkdir -p /content/drive/MyDrive/lunar_crater_vlm/results/predictions/pilot_v2
!mkdir -p /content/drive/MyDrive/lunar_crater_vlm/results/predictions/test_v2
!mkdir -p /content/drive/MyDrive/lunar_crater_vlm/results/geometry
!mkdir -p /content/drive/MyDrive/lunar_crater_vlm/results/metrics/pilot_v2
!mkdir -p /content/drive/MyDrive/lunar_crater_vlm/results/metrics/test_v2
!mkdir -p /content/drive/MyDrive/lunar_crater_vlm/results/figures_vlm_v2
!mkdir -p /content/drive/MyDrive/lunar_crater_vlm/results/logs
```

*(Eğer `colabx` ile doğrudan workspace senkronize ediliyorsa çıktıları doğrudan proje içindeki `results/predictions/pilot_v2` ve `results/predictions/test_v2` altına yazmak yeterlidir; `colab_run.sh` bu yolları kullanır.)*

---

## 2. Depoyu Güncelle / Klonla ve Bağımlılıkları Kur

> `<REPO_URL>` yerine GitHub depo adresini yaz. Depo zaten varsa `git pull` ile güncel `VLM` commit'ini al.

```bash
%cd /content
!git clone -b VLM <REPO_URL> Lunar_Crater_VLM
%cd /content/Lunar_Crater_VLM
!git status -sb
```

Bağımlılıkları kur (`bitsandbytes>=0.43` Linux/Colab ortamında otomatik kurulur):

```bash
!pip install -q --upgrade pip
!pip install -q -r requirements.txt
```

Hızlı ortam doğrulaması (tüm birim ve entegrasyon testleri):

```bash
!python -m pytest -q
```

Beklenen sonuç: `80 passed`.

---

## 3. Hızlı Tek-Komut Seçeneği (`colab_run.sh`)

Eğer proje dizininde doğrudan çalışıyorsan (ör. `colabx` veya yerel Colab klasörü):

1. **Önce sadece Pilot v2 doğrulaması:**
   ```bash
   !bash colab_run.sh --pilot-only
   ```
   Bu komut sırasıyla `pilot_v2_smoke` (1 görüntü `B0-v2`) → `pilot_v2` (10 görüntü × 14 koşul) → `--audit-only` → `results/metrics/pilot_v2/summary.csv` adımlarını çalıştırır ve durur.

2. **Pilot v2 parse hata oranları onaylandıktan sonra tüm `test_v2` (8.400 soru) + değerlendirme + grafikler:**
   ```bash
   !bash colab_run.sh
   ```
   (`pilot_v2` zaten tamamlandığı için `--resume` sayesinde tekrar çalıştırılmaz, doğrudan `test_v2` Grup A → B → C → D çalışır.)

---

## 4. Adım Adım Çalıştırma (Google Drive Yolları ile)

Ortam değişkenlerini ayarla:

```bash
export MODEL_ID="llava-hf/llava-1.5-13b-hf"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export BASE="/content/drive/MyDrive/lunar_crater_vlm/results"
```

### 4.1 Tek Görüntü Smoke Testi (`B0-v2`, 4 soru)

```bash
!python -m experiments.experiment_runner \
  --split pilot \
  --runs B0-v2 \
  --limit 1 \
  --backend hf_llava \
  --model-id "$MODEL_ID" \
  --device cuda \
  --quantization 4bit \
  --out-dir "$BASE/predictions/pilot_v2_smoke"
```

Kontrol edilecekler (`pilot_v2_smoke/B0-v2.jsonl`):
- `peak_vram_mb` değeri GPU VRAM sınırının altında mı?
- `parse_status` değerleri (özellikle `count`) `"ok"` mu?
- `prompt_version == "v2.0"` ve `model_version == "llava-1.5-13b-hf-v1"` görünüyor mu?

### 4.2 Pilot v2 Deneyi (10 Görüntü × 14 Koşul = 560 Soru)

```bash
!python -m experiments.experiment_runner \
  --split pilot \
  --backend hf_llava \
  --model-id "$MODEL_ID" \
  --device cuda \
  --quantization 4bit \
  --out-dir "$BASE/predictions/pilot_v2"

!python -m experiments.experiment_runner \
  --split pilot \
  --out-dir "$BASE/predictions/pilot_v2" \
  --audit-only

!python -m src.evaluation.run_evaluation \
  --records "$BASE/predictions/pilot_v2/*.jsonl" \
  --reference results/geometry/pilot/oracle.json \
  --geometry hough=results/geometry/pilot/hough.json corrupted=results/geometry/pilot/corrupted.json \
  --out "$BASE/metrics/pilot_v2"
```

**Dur ve kontrol et:** `$BASE/metrics/pilot_v2/summary.csv` dosyasındaki `parse_failure_rate` sütununu incele (v1'deki %80–100 `count` hataları belirgin şekilde düşmüş olmalı). Onay alındıktan sonra Bölüm 5'e geç.

---

## 5. Nihai Deneyler — `test_v2` (150 Görüntü × 14 Koşul = 8.400 Soru)

`results/geometry/hough.json` ve `results/geometry/corrupted.json` artık depoda (`VLM` branch'inde) hazırdır. Colab oturum süresi sınırlı olduğundan 14 çalıştırmayı **4 grup** halinde yürüt:

### Grup A — B0 ve B1 (4 çalıştırma = 2.400 soru)

```bash
!python -m experiments.experiment_runner \
  --split test \
  --runs B0-v2 B1-oracle-v2 B1-hough-v2 B1-corrupted-v2 \
  --backend hf_llava \
  --model-id "$MODEL_ID" \
  --device cuda \
  --quantization 4bit \
  --out-dir "$BASE/predictions/test_v2"
```

### Grup B — B2 (3 çalıştırma = 1.800 soru)

```bash
!python -m experiments.experiment_runner \
  --split test \
  --runs B2-oracle-v2 B2-hough-v2 B2-corrupted-v2 \
  --backend hf_llava \
  --model-id "$MODEL_ID" \
  --device cuda \
  --quantization 4bit \
  --out-dir "$BASE/predictions/test_v2"
```

### Grup C — B3 (3 çalıştırma = 1.800 soru)

```bash
!python -m experiments.experiment_runner \
  --split test \
  --runs B3-oracle-v2 B3-hough-v2 B3-corrupted-v2 \
  --backend hf_llava \
  --model-id "$MODEL_ID" \
  --device cuda \
  --quantization 4bit \
  --out-dir "$BASE/predictions/test_v2"
```

### Grup D — B3-T ve K2 (4 çalıştırma = 2.400 soru)

```bash
!python -m experiments.experiment_runner \
  --split test \
  --runs B3-T-hough-v2 K2-oracle-v2 K2-hough-v2 K2-corrupted-v2 \
  --backend hf_llava \
  --model-id "$MODEL_ID" \
  --device cuda \
  --quantization 4bit \
  --out-dir "$BASE/predictions/test_v2"
```

---

## 6. Bütünlük Denetimi ve Nihai Değerlendirme (`test_v2`)

Tüm 14 çalıştırmada eksik veya yinelenen kayıt olmadığını doğrula:

```bash
!python -m experiments.experiment_runner \
  --split test \
  --out-dir "$BASE/predictions/test_v2" \
  --audit-only
```

- Her bir `run_id` için `present_unique == 600` (`150 × 4`), `missing_count == 0`, `duplicate_attempt_count == 0` olmalıdır.
- Geçici `runtime_error` oluştuysa yalnızca başarısız örnekleri yeniden çalıştırmak için aynı komuta `--retry-failed-only` eklenebilir (ham kayıtlar silinmez, yeni deneme eklenir).

Nihai metrik, 9 doğrulayıcı test (Holm + 1000 bootstrap GA) ve alt grup tablolarını üret:

```bash
!python -m src.evaluation.run_evaluation \
  --records "$BASE/predictions/test_v2/*.jsonl" \
  --reference data/annotations/annotations.json \
  --geometry \
    hough=results/geometry/hough.json \
    corrupted=results/geometry/corrupted.json \
  --out "$BASE/metrics/test_v2"
```

Grafikler ve özet tablo (Öğrenci 1 aracı):

```bash
!python -m src.evaluation.report_figures \
  --metrics "$BASE/metrics/test_v2" \
  --out "$BASE/figures_vlm_v2"
```

---

## 7. Sorun Giderme

| Sorun | Çözüm |
|---|---|
| `CUDA out of memory` (OOM) | `--quantization 4bit` ve `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` kullan; hâlâ oluyorsa `configs/model.yaml` içinde `enable_cpu_offload: true` ve `max_memory_gpu_gib: 13.5` ayarla. |
| Colab oturumu ortada koptu | Drive'ı/ortamı tekrar bağla, aynı `experiment_runner` komutunu olduğu gibi yeniden çalıştır (`--resume` varsayılan olarak açıktır). |
| K2 görüntüsüz hata verirse | `configs/model.yaml` içinde varsayılan olarak `k2_image_mode: "neutral_gray"` (224×224 nötr gri görüntü) ayarlıdır ve her satırda `k2_image_mode` alanı loglanır (M19/P05). |

---

## 8. Claude İçin Kısa Görev Kontrol Listesi (v2)

Colab ortamında Claude'a doğrudan şu sırayı takip ettirebilirsin:
1. `VLM` branch'inin güncel sürümünü (`1c42377` veya üstü) doğrula, GPU türünü (`nvidia-smi`) raporla, `requirements.txt` kur ve `python -m pytest -q` ile **80 passed** al.
2. Eski `v1` çıktı klasörlerine (`results/predictions/pilot`, `results/predictions/test`) **dokunma**.
3. Önce **sadece Pilot v2** çalıştır: `bash colab_run.sh --pilot-only` (veya Bölüm 4 komutlarıyla Drive'daki `pilot_v2` klasörüne).
4. `results/metrics/pilot_v2/summary.csv` içindeki `parse_failure_rate` özetini (özellikle `count`, `location`, `size` için) ve `pilot_v2` `--audit-only` sonucunu kullanıcıya raporla, **onay bekle**.
5. Onay aldıktan sonra `test_v2` (Grup A → B → C → D, toplam 14 koşul / 8.400 soru) çalıştır (`bash colab_run.sh` veya Bölüm 5 komutları), her grup sonunda `--audit-only` çıktısını paylaş ve en sonda `run_evaluation.py` + `report_figures.py` ile `results/metrics/test_v2` ve `results/figures_vlm_v2` çıktılarını üret.
