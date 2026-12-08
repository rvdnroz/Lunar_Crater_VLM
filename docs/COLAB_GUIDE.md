# Google Colab Çalıştırma Rehberi (Öğrenci 3 — LLaVA-LE)

Bu belge, **Lunar Crater VLM** projesinin Öğrenci 3 (VLM çıkarımı ve 14 deney koşulu) hattını Google Colab GPU ortamında kesintisiz, tekrarlanabilir ve bilimsel protokole (`docs/EXPERIMENT_PROTOCOL.md`) tam uyumlu şekilde çalıştırmak için hazırlanmıştır. Hem doğrudan kullanıcı hem de Colab üzerinde görev yürüten bir yapay zekâ ajanı (ör. Claude) bu adımları sırasıyla uygulayabilir.

---

## 0. Kritik Kurallar (Başlamadan Önce Oku)

1. **Donanım ve nicemleme sabitliği:** 14 nihai çalıştırmanın tamamı **aynı GPU sınıfında** (ör. hepsi `T4 15–16 GB` + `4bit` NF4) ve aynı paket sürümleriyle koşulmalıdır. Farklı kolları farklı nicemlemelerle çalıştırma.
2. **Çıktıları mutlaka Google Drive'a yaz:** Colab yerel diski oturum kapandığında silinir. Tüm tahmin JSONL dosyalarını `--out-dir` ile Google Drive'daki kalıcı bir klasöre yönlendir.
3. **Checkpoint / Resume:** `experiments/experiment_runner.py` her soruyu anında satır satır (`append-only` + `fsync`) yazar. Oturum kopsa bile aynı komutu yeniden çalıştırmak (varsayılan `--resume`) kaldığı sorudan devam eder.
4. **Pilot / Test ayrımı (K8):** Önce `pilot` (10 görüntü) ile model ağırlıklarını, VRAM kullanımını, sorgu süresini ve JSON ayrıştırma oranını doğrula. Test görüntülerine (`test`, 150 görüntü) bakarak prompt veya dedektör ayarı değiştirme.
5. **Sabit üretim ayarları:** `configs/model.yaml` içindeki `do_sample: false`, `temperature: 0.0` ve `retry_on_parse_failure: 1` ayarlarını değiştirme.

---

## 1. Colab Runtime ve Google Drive Kurulumu

Colab menüsünden **Runtime → Change runtime type → T4 GPU** (veya Colab Pro varsa **L4 / A100**) seç.

```python
from google.colab import drive
drive.mount("/content/drive")
```

GPU ve bellek durumunu doğrula:

```bash
!nvidia-smi
```

Kalıcı Drive klasörlerini oluştur:

```bash
!mkdir -p /content/drive/MyDrive/lunar_crater_vlm/results/predictions/pilot
!mkdir -p /content/drive/MyDrive/lunar_crater_vlm/results/predictions/test
!mkdir -p /content/drive/MyDrive/lunar_crater_vlm/results/geometry
!mkdir -p /content/drive/MyDrive/lunar_crater_vlm/results/metrics
!mkdir -p /content/drive/MyDrive/lunar_crater_vlm/results/logs
```

---

## 2. Depoyu Klonla ve Bağımlılıkları Kur

> `<REPO_URL>` yerine GitHub depo adresini yaz.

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
!pytest -q
```

Beklenen sonuç: `80 passed`.

---

## 3. LLaVA-LE Model Ağırlığını Belirle ve Tek Görüntüde Doğrula (M01–M04)

`MODEL_ID` değişkenine `LLaVA-LE` (arXiv:2603.24696) Hugging Face kimliğini veya Drive'daki yerel ağırlık klasörünü ver. (Eğer ağırlık kapalı/gated ise `HF_TOKEN` ortam değişkenini ayarla.)

```bash
export MODEL_ID="llava-hf/llava-1.5-13b-hf"   # LLaVA-LE HF kimliği veya /content/drive/MyDrive/... yolu ile değiştir
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
# Gerekirse: export HF_TOKEN="hf_..."
```

Tek pilot görüntüde (`B0-v1`, 4 soru) hızlı fizibilite testi:

```bash
!python -m experiments.experiment_runner \
  --split pilot \
  --runs B0-v1 \
  --limit 1 \
  --backend hf_llava \
  --model-id "$MODEL_ID" \
  --device cuda \
  --quantization 4bit \
  --out-dir /content/drive/MyDrive/lunar_crater_vlm/results/predictions/pilot_smoke
```

Kontrol edilecekler (`pilot_smoke/B0-v1.jsonl` dosyasından):
- `peak_vram_mb` değeri T4 sınırının (~15.000 MB) altında mı?
- `latency_ms` (sorgu başına süre) ortalama kaç saniye? (`8400 * (latency_ms / 1000) / 3600` toplam tahmini saat verir.)
- `parse_status` değerleri `"ok"` mu?

---

## 4. Pilot Deneyi (10 Görüntü × 14 Koşul = 560 Soru)

Tek görüntü testi başarılıysa 10 pilot görüntünün tamamında 14 koşulu çalıştır:

```bash
!python -m experiments.experiment_runner \
  --split pilot \
  --backend hf_llava \
  --model-id "$MODEL_ID" \
  --device cuda \
  --quantization 4bit \
  --out-dir /content/drive/MyDrive/lunar_crater_vlm/results/predictions/pilot
```

Eksik/hata denetimi (model yüklemeden):

```bash
!python -m experiments.experiment_runner \
  --split pilot \
  --out-dir /content/drive/MyDrive/lunar_crater_vlm/results/predictions/pilot \
  --audit-only
```

Pilot sonuçlarını Öğrenci 1'in değerlendirme hattından geçir:

```bash
!python -m src.evaluation.run_evaluation \
  --records "/content/drive/MyDrive/lunar_crater_vlm/results/predictions/pilot/*.jsonl" \
  --reference results/geometry/pilot/oracle.json \
  --geometry hough=results/geometry/pilot/hough.json corrupted=results/geometry/pilot/corrupted.json \
  --out /content/drive/MyDrive/lunar_crater_vlm/results/metrics/pilot
```

---

## 5. Nihai Deneyler (150 Görüntü × 14 Koşul = 8.400 Soru)

Colab oturum süresi sınırlı olduğundan 14 çalıştırmayı **4 grup** halinde yürütmek en güvenlisidir. İlk `test` çalıştırmasında `experiment_runner.py`, Öğrenci 2'nin dondurulmuş `configs/detector.yaml` ayarlarıyla 150 görüntü için `results/geometry/hough.json` ve `results/geometry/corrupted.json` dosyalarını otomatik üretir.

### Grup A — B0 ve B1 (4 çalıştırma = 2.400 soru)

```bash
!python -m experiments.experiment_runner \
  --split test \
  --runs B0-v1 B1-oracle-v1 B1-hough-v1 B1-corrupted-v1 \
  --backend hf_llava \
  --model-id "$MODEL_ID" \
  --device cuda \
  --quantization 4bit \
  --out-dir /content/drive/MyDrive/lunar_crater_vlm/results/predictions/test
```

Üretilen 150 görüntülük geometri dosyalarını hemen Drive'a yedekle (bir sonraki Colab oturumunda tekrar üretmek gerekmesin):

```bash
!cp results/geometry/hough.json results/geometry/corrupted.json /content/drive/MyDrive/lunar_crater_vlm/results/geometry/
```

> **Yeni bir Colab oturumunda devam ederken** depoyu tekrar klonladıktan sonra Drive'daki geometri dosyalarını geri kopyala:
> ```bash
> !mkdir -p results/geometry
> !cp /content/drive/MyDrive/lunar_crater_vlm/results/geometry/*.json results/geometry/
> ```

### Grup B — B2 (3 çalıştırma = 1.800 soru)

```bash
!python -m experiments.experiment_runner \
  --split test \
  --runs B2-oracle-v1 B2-hough-v1 B2-corrupted-v1 \
  --backend hf_llava \
  --model-id "$MODEL_ID" \
  --device cuda \
  --quantization 4bit \
  --out-dir /content/drive/MyDrive/lunar_crater_vlm/results/predictions/test
```

### Grup C — B3 (3 çalıştırma = 1.800 soru)

```bash
!python -m experiments.experiment_runner \
  --split test \
  --runs B3-oracle-v1 B3-hough-v1 B3-corrupted-v1 \
  --backend hf_llava \
  --model-id "$MODEL_ID" \
  --device cuda \
  --quantization 4bit \
  --out-dir /content/drive/MyDrive/lunar_crater_vlm/results/predictions/test
```

### Grup D — B3-T ve K2 (4 çalıştırma = 2.400 soru)

```bash
!python -m experiments.experiment_runner \
  --split test \
  --runs B3-T-hough-v1 K2-oracle-v1 K2-hough-v1 K2-corrupted-v1 \
  --backend hf_llava \
  --model-id "$MODEL_ID" \
  --device cuda \
  --quantization 4bit \
  --out-dir /content/drive/MyDrive/lunar_crater_vlm/results/predictions/test
```

---

## 6. Bütünlük Denetimi ve Nihai Değerlendirme

Tüm 14 çalıştırmada eksik veya yinelenen kayıt olmadığını doğrula:

```bash
!python -m experiments.experiment_runner \
  --split test \
  --out-dir /content/drive/MyDrive/lunar_crater_vlm/results/predictions/test \
  --audit-only
```

- Her bir `run_id` için `present_unique == 600` (`150 × 4`), `missing_count == 0`, `duplicate_attempt_count == 0` olmalıdır.
- Eğer geçici çalışma zamanı hatası (`runtime_error`) oluştuysa yalnızca başarısız örnekleri yeniden çalıştırmak için aynı komuta `--retry-failed-only` eklenebilir (ham kayıtlar silinmez, yeni deneme eklenir).

Nihai metrik, 9 doğrulayıcı test (Holm + 1000 bootstrap GA) ve alt grup tablolarını üret:

```bash
!python -m src.evaluation.run_evaluation \
  --records "/content/drive/MyDrive/lunar_crater_vlm/results/predictions/test/*.jsonl" \
  --reference data/annotations/annotations.json \
  --geometry \
    hough=/content/drive/MyDrive/lunar_crater_vlm/results/geometry/hough.json \
    corrupted=/content/drive/MyDrive/lunar_crater_vlm/results/geometry/corrupted.json \
  --out /content/drive/MyDrive/lunar_crater_vlm/results/metrics/test
```

Grafikler ve özet tablo (Öğrenci 1 aracı):

```bash
!python -m src.evaluation.report_figures \
  --metrics /content/drive/MyDrive/lunar_crater_vlm/results/metrics/test \
  --out /content/drive/MyDrive/lunar_crater_vlm/results/figures
```

---

## 7. Sorun Giderme

| Sorun | Çözüm |
|---|---|
| `CUDA out of memory` (OOM) | `--quantization 4bit` ve `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` kullan; hâlâ oluyorsa `configs/model.yaml` içinde `enable_cpu_offload: true` ve `max_memory_gpu_gib: 13.5` ayarla. |
| Colab oturumu ortada koptu | Drive'ı tekrar bağla, repoyu aç, aynı `experiment_runner` komutunu olduğu gibi yeniden çalıştır (`--resume` varsayılan olarak açıktır). |
| `LLaVA-LE` ağırlıkları özel LLaVA repo biçimindeyse | Önce `HuggingFaceLlavaBackend` ile `AutoProcessor` / `LlavaForConditionalGeneration` yüklemesini dene; eğer ağırlık yalnızca eski `llava` kütüphanesi formatındaysa `src/vlm/model_loader.py` içine ikinci bir backend sınıfı ekle ve `VLMBackend` protokolünü uygula (diğer hiçbir dosyayı değiştirmek gerekmez). |
| K2 görüntüsüz hata verirse | `configs/model.yaml` içinde varsayılan olarak `k2_image_mode: "neutral_gray"` (224×224 nötr gri görüntü) ayarlıdır ve her satırda `k2_image_mode` alanı loglanır (M19/P05). |

---

## 8. Claude İçin Kısa Görev Kontrol Listesi

Colab ortamında Claude'a doğrudan şu sırayı takip ettirebilirsin:
1. Drive'ı bağla, GPU türünü (`nvidia-smi`) ve boş VRAM'i raporla.
2. `VLM` dalını klonla, `requirements.txt` kur, `pytest -q` ile 80 testin geçtiğini doğrula.
3. Verilen `MODEL_ID` ile `--split pilot --runs B0-v1 --limit 1 --quantization 4bit` smoke testini çalıştır; `latency_ms`, `peak_vram_mb` ve `parse_status` özetini raporla.
4. Onay aldıktan sonra önce `pilot` (14 koşul), ardından Grup A → B → C → D sırasıyla `test` (150 görüntü, 8.400 soru) çalıştırmalarını Drive'a kaydet.
5. Her grup sonunda `--audit-only` çıktısını paylaş ve en sonda `run_evaluation.py` + `report_figures.py` çıktılarını üret.
