# RTX 5090 Çalıştırma Rehberi (Öğrenci 3, VLM v3)

Bu rehber v3 hattını (`llava-hf/llava-1.5-13b-hf`, 4bit NF4, `prompt_version: "v3.0"`) Colab yerine yerel bir
RTX 5090 makinesinde çalıştırmak içindir. Tek giriş noktası `scripts/run_5090.sh`'tir. Drive, rclone ve tarayıcı gerekmez.
Mevcut durum ve kurallar için önce `docs/DEVAM_NOTLARI.md` dosyasını oku.

## 1. Gereksinimler

| Konu | Gereksinim |
|---|---|
| İşletim sistemi | Linux veya Windows'ta WSL2 (Ubuntu). `requirements.txt` bitsandbytes'ı yalnızca Linux'ta kurar |
| GPU | RTX 5090 (Blackwell, sm_120), 32 GB. 4bit 13B için ~8–10 GB yeterli |
| Sürücü / CUDA | NVIDIA sürücüsü CUDA 12.8'i desteklemeli (`nvidia-smi` ile kontrol et) |
| PyTorch | CUDA 12.8 derlemeli (`cu128`), sürüm 2.7 veya üstü. Eski torch sm_120'yi tanımaz |
| bitsandbytes | 0.45 veya üstü (Blackwell desteği olan sürüm) |
| Disk / ağ | Model ağırlıkları ~26 GB (ilk çalıştırmada Hugging Face'ten iner), repo ~100 MB |
| Python | 3.10–3.12 |

## 2. Kurulum

```bash
git clone -b AI https://github.com/rvdnroz/Lunar_Crater_VLM.git
cd Lunar_Crater_VLM
bash scripts/run_5090.sh --setup      # .venv + torch(cu128) + requirements + bitsandbytes
bash scripts/run_5090.sh --check      # GPU, torch, bitsandbytes 4bit ve pytest (beklenen: tüm testler geçer, şu an 81 passed)
```

`--check` şunları doğrular: `configs/experiments.yaml` içinde `prompt_version: "v3.0"`, CUDA'nın görünmesi,
torch'un GPU mimarisini tanıması, boş VRAM ≥ 12 GiB, küçük bir 4bit NF4 katmanının GPU'da çalışması,
GPU adında "5090" geçmesi (protokol: tüm koşular aynı GPU'da). Başka bir GPU'yu bilerek kullanacaksan
`ALLOW_OTHER_GPU=1`. Aşağıdaki hatalardan biri çıkarsa Bölüm 5'e bak.

Model ağırlıklarını başka bir diske indirmek istersen önce `export HF_HOME=/büyük/disk/hf` ayarla.
Giriş yapmadan indirme yavaş olabilir; istersen `huggingface-cli login`.

## 3. Çalıştırma

Önerilen sıra (her adım ayrı onay noktasıdır):

```bash
bash scripts/run_5090.sh --smoke-only   # 3 görüntü, B0-v3 + B2-oracle-v3 (birkaç dakika)
bash scripts/run_5090.sh --pilot-only   # smoke + pilot_v3 (560 soru) + pilot değerlendirme
bash scripts/run_5090.sh --test-only    # test_v3: 14 koşul x 150 görüntü x 4 soru = 8.400 soru, denetim, değerlendirme, grafikler
bash scripts/run_5090.sh                # hepsi arka arkaya
```

- Her adım checkpoint'lidir. Çalışma kesilirse (elektrik, terminal kapanması, Ctrl+C) **aynı komutu tekrar çalıştır**;
  runner satır satır (`fsync`) yazdığı için kaldığı sorudan devam eder.
- Uzun koşuyu terminal kapansa da sürdürmek için: `tmux new -s vlm` içinde çalıştır veya
  `nohup bash scripts/run_5090.sh --test-only > results/logs/5090/nohup.out 2>&1 &`.
- Çalışırken her 60 sn'de dosya başına satır sayısı ekrana yazılır (örn. `B0-v3=312 B1-oracle-v3=0 ...`);
  bir koşul 600 satıra (test) veya 40 satıra (pilot) ulaşınca biter. Elle de bakabilirsin:
  `wc -l results/predictions/test_v3/*.jsonl`.
- Tüm çıktı ayrıca `results/logs/5090/run_<zaman>.log` dosyasına yazılır. Ortam raporu `env_<zaman>.txt` dosyasındadır.
- Betik, `test_v3` sonunda eksik (`missing`) veya hatalı (`fail`) koşul bulursa önce resume, sonra `--retry-failed-only`
  ile bir kez tamamlamayı dener ve denetimi yeniden yazdırır.

## 4. Çıktılar ve kabul ölçütleri

| Yol | İçerik |
|---|---|
| `results/predictions/pilot_v3_smoke_5090/` | 5090 smoke kayıtları (T4 smoke `pilot_v3_smoke/` ile karşılaştırılabilir) |
| `results/predictions/pilot_v3/` | 14 koşul x 40 kayıt |
| `results/metrics/pilot_v3/summary.csv` | pilot özeti (`n_parse_failed`, `count_mae`, `micro_f1`, `hallucination_any_share`, `copy_rate_mean`) |
| `results/predictions/test_v3/` | 14 koşul x 600 kayıt |
| `results/metrics/test_v3/` | `summary.csv`, `confirmatory_tests.csv` (9 test, `p_holm`, `reject_h0`), `subgroups.csv`, `image_metrics.csv`, `results_table.md` |
| `results/figures_vlm/v3/` | `fig_main_metrics.png`, `fig_confirmatory.png`, `fig_subgroups.png` |

Kabul ölçütleri (`test_v3`):
- Denetimde 14 koşulun hepsinde `present_unique == expected_unique == 600`, `missing=0`, `fail=0`.
- Hiçbir `runtime_error` kalmamış olmalı. Kalırsa `--retry-failed-only` ile tamamla.
- `configs/` ve `src/vlm/prompts.py` hiç değişmemiş olmalı (`git diff --stat` boş).

Betik tahmin dosyalarını `results/predictions/` altına yazar. Bu klasör gitignore'da değildir; sonuçları paylaşmak
istersen `git add results/predictions/test_v3 results/metrics/test_v3 results/figures_vlm/v3` ile ekleyebilirsin.

## 5. Sorun giderme

| Belirti | Neden / çözüm |
|---|---|
| `CUDA yok` | CPU derlemeli torch kurulu. `bash scripts/run_5090.sh --setup` (cu128 indeksinden kurar) |
| `torch bu GPU mimarisini (sm_120) desteklemiyor` | torch çok eski. `pip install -U torch --index-url https://download.pytorch.org/whl/cu128` |
| bitsandbytes `CUDA Setup failed` / `no kernel image` | `pip install -U "bitsandbytes>=0.45"`; `python -m bitsandbytes` tanılama çıktısına bak |
| `Boş VRAM 12 GiB altında` | `nvidia-smi` ile VRAM'i tutan işlemi kapat (masaüstü, başka model) |
| `GPU '...' RTX 5090 değil` | Beklenen davranış; bilerek farklı GPU için `ALLOW_OTHER_GPU=1` |
| `CUDA out of memory` | 4bit'te beklenmez. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` zaten ayarlı. Başka GPU işlemini kapat. Gerekirse `configs/model.yaml` içinde `enable_cpu_offload: true` (protokol değişikliği; belgele) |
| HF indirmesi kesiliyor | Aynı komutu tekrar çalıştır, indirme kaldığı yerden devam eder |
| pytest tüm testleri geçmiyor | `SKIP_TESTS=1` ile geçme; hatayı oku. Gerçek model gerektirmeyen testlerdir |
| Çıktı JSON'u bozuk (parse hatası) | `parse_status` sütununa ve `raw_response`'a bak; promptları DEĞİŞTİRME (protokol) |
| `report_figures: unrecognized arguments: --metrics` | Doğru bayrak `--tables`. `scripts/run_5090.sh` düzeltilmiş halini kullanır. `scripts/colab_run.sh` ve `docs/COLAB_GUIDE.md` eski bayrağı içerir |

## 6. Güvenlik ve bütünlük kuralları

1. `configs/model.yaml`, `configs/experiments.yaml` ve `src/vlm/prompts.py` değiştirilmez. Sabit: v3.0, llava-1.5-13b-hf, 4bit NF4,
   `do_sample: false`, `temperature: 0.0`, `retry_on_parse_failure: 1`.
2. Eski `v1` ve `v2` çıktı klasörlerine (`results/predictions/pilot`, `pilot_v2`, `test`, ...) dokunulmaz, üzerine yazılmaz.
3. Test görüntüleri incelenerek prompt veya dedektör ayarı değiştirilmez. Pilot sonuçlarına bakarak da prompt ayarlanmaz.
4. 14 koşulun hepsi aynı donanımda ve aynı paket sürümleriyle çalışır. Yarıda GPU/paket değiştirme; değişirse `env_*.txt` raporlarıyla belgele.
5. `--no-resume` kullanma; mevcut kayıtları silmez ama yeniden çalıştırır. Gerekmedikçe kullanma.
