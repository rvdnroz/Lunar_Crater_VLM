# Devam Notları (2026-12-10) — Öğrenci 3, VLM v3

Bu dosya, çalışmayı başka bir makinede (RTX 5090) kaldığı yerden sürdürmek için yazıldı. Dal: `AI`.
Çalıştırma talimatı: `docs/RTX5090_GUIDE.md`. Protokol: `docs/EXPERIMENT_PROTOCOL.md`.

## 1. Neredeyiz

| Konu | Durum |
|---|---|
| Kod / promptlar | v3.0 (tip yer tutuculu JSON promptlar) hazır ve sabit. Testler: 81 passed |
| v1 koşusu | Tamamlandı (Türkçe promptlar, %80–100 `count` parse hatası). Arşivde: `results/predictions/pilot`, `test` |
| v2 koşusu | Pilot kısmen (523/560). Model `count=5` ve `0.25, 0.42, 0.08` örnek sayılarını kopyaladı. Arşivde: `pilot_v2` |
| v3 smoke (T4) | 24/24 `parse ok`. `B0-v3` count her 3 görüntüde `10` çıktı. Kayıtlar `results/predictions/pilot_v3_smoke/` |
| v3 pilot (T4, Colab) | **Koşu kayboldu** (kayıtlar runtime diskindeydi). Yalnızca ekran özeti elde (bkz. 3) |
| v3 test (T4, Colab) | **Koşu kayboldu.** Grup A bitmişti (4 koşul x 600, `ok=600 fail=0`), ham kayıtlar yok |
| Yapılacak | `pilot_v3` ve `test_v3`'ün **tamamı** RTX 5090'da yeniden. Tek komut: `bash scripts/run_5090.sh` |

Neden 5090: T4'te ~8,9 sn/soru ile 8.960 soru ~21 saat sürüyor, Colab oturumu kopunca sonuçlar
Drive'a yüklenmeden kayboldu (2026-12-09 ~23:35'te bağlantı kesildi, ~11,5 birim harcandı). 5090'da bellek bant genişliği
~5–6 kat fazla olduğundan çok daha hızlı beklenir (tahmin, ölçülmedi).

## 2. Değişmeyecek kurallar

1. `configs/model.yaml`, `configs/experiments.yaml`, `src/vlm/prompts.py` değişmez (v3.0, `llava-1.5-13b-hf`, 4bit NF4,
   `do_sample: false`, `temperature: 0.0`).
2. Eski v1/v2 çıktılarına dokunulmaz.
3. Test görüntülerine veya pilot sonuçlarına bakarak prompt/dedektör ayarı yapılmaz (K8 kapısı).
4. `pilot_v3` ve `test_v3` aynı GPU'da (5090) ve aynı paket sürümleriyle koşulur. T4 smoke kayıtları analizde kullanılmaz.
5. Onay akışı: pilot sonucunu kullanıcıya raporla. Kullanıcı daha önce tüm hattın durmadan çalışmasını istedi
   (`bash scripts/run_5090.sh`); yine de `--pilot-only` ile başlayıp `parse_failure_rate` özetini görmek güvenli bir ön adımdır.

## 3. T4'teki kayıp pilot koşusundan elde kalan bilgi

Kaynak: `results/logs/colab_t4_20261209/progress_lost_run.txt` (Colab ekran çıktısı; ham kayıtlar yok). Aşağıdakiler
**ön bulgudur** (10 görüntü), 5090 koşusuyla yeniden doğrulanmalıdır.

- Parse: 560 sorunun 558'i `ok` (%99.6). Hatalar: `B2-oracle-v3` location (1), `B2-corrupted-v3` size (1).
- `B0` (aday yok): `count_mae` 20.8, model sabit ~10 yazıyor; location/size F1 0.00, halüsinasyon payı 1.0.
- Aday verilen koşullar: oracle'da `count_mae` 0.0 (adayların sayısını yazıyor), hough'da 5.1. `copy_rate` 0.57–0.88.
- `K2` (nötr gri görüntü) ile `B3` (gerçek görüntü) neredeyse aynı: `K2-oracle` location F1 0.446, `B3-oracle` 0.475.
  Yorum (kanıtlanmadı): model görüntüden bağımsız olarak verilen geometriyi kopyalıyor, görüntü katkısı küçük.
- 9 doğrulayıcı testten 4'ü reddedildi (H1a, H1c, H3a, H3c; p_holm 0.018–0.027), hepsi `count_abs_error`. F1 ve halüsinasyon testlerinde
  fark yok. n=10 olduğundan bu pilot düzeyinde bir göstergedir.
- `test_v3` Grup A (B0, B1-oracle, B1-hough, B1-corrupted): 4 koşulun her birinde 600/600 kayıt, `ok=600 fail=0`.

## 4. Bilinen sorunlar

- `scripts/colab_run.sh` ve `docs/COLAB_GUIDE.md`, son adımda `report_figures --metrics` kullanıyor; doğru bayrak `--tables`.
  Colab hattı bu adımda düşerdi. `scripts/run_5090.sh` düzeltilmiş halini kullanır. Colab dosyalarına dokunulmadı.
- Colab'da çıktı yalnızca `experiment_runner` çağrısı bitince basıldığı için ilerleme görünmez. `scripts/run_5090.sh` her dakika
  dosya başına satır sayısını yazdırarak bunu giderir.
- Colab hattında sonuçlar yalnızca koşu bitince Drive'a yüklenir; uzun oturumda runtime kaybı tüm işi götürür.
  5090 hattı sonuçları doğrudan yerel diske satır satır `fsync` ile yazar.

## 5. Sıradaki adımlar

1. 5090'da `bash scripts/run_5090.sh --setup`, `--check`, `--smoke-only` (T4 smoke ile `count` değerlerini karşılaştır).
2. `bash scripts/run_5090.sh --pilot-only`: `results/metrics/pilot_v3/summary.csv` içindeki `n_parse_failed` ve `parse_failure_rate` özetini rapora yaz.
3. `bash scripts/run_5090.sh --test-only`: denetim tablosu (14 koşul x 600), `summary.csv`, `confirmatory_tests.csv` (p_holm, reject_h0).
4. Sonuçları `docs/PROGRESS.md` dosyasına işle; `results/predictions/test_v3`, `results/metrics/*_v3`, `results/figures_vlm/v3` çıktılarını commit'le.
5. Karar bekleyen: K2 ≈ B3 bulgusunun (görüntü katkısı yok) makaledeki yorumu ve `copy_rate` (D21) kontrolü.
