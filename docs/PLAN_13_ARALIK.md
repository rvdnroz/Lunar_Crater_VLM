# 13 Aralık Teslim Planı (3 öğrenci)

**Güncelleme:** 2026-12-11 · **Teslim:** 2026-12-13 · **Dal:** `AI`

**Amaç:** Sonuçları öneride tanımlandığı biçimde raporlamak ve makale taslağını bitirmek. v3.1 testi yapılmadı (pilot kapısı geçilemedi); asıl sonuç v3'tür.

**Ana mesaj (taslak):** Geometri vermek konum skorunu artırıyor, ancak kontrol koşulları (K1, K2) bu artışın büyük oranda verilen geometrinin kopyalanmasından geldiğini gösteriyor.

---

## 1. Şu anki durum

### Biten işler

| İş | Kanıt |
|---|---|
| 150 test + 10 pilot etiket; 30 görüntü kör tekrar | `data/annotations/`, `data/metadata/agreement_report.csv` |
| LLaVA-1.5-13B testi, 14 koşul, ilk Hough profili (v3) | `results/predictions/test_v3/`, `results/metrics/test_v3/` |
| LLaVA, Hough koşulları `large_arc` ile (v4) | `results/predictions/test_v4/`, `results/metrics/test_v4/` |
| Ek deney: Qwen3-VL-8B, 14 koşul | `results/predictions/test_qwen/`, `results/metrics/test_qwen/` |
| Yumuşak eşleşme, alt gruplar, süre ve bellek, Hough tablosu, örnek şekli | `results/metrics/ikincil/` |
| Morfoloji hakem puanlaması (LLaVA v3, 2.100 cevap) | `results/metrics/test_v3/judge/` (bitti; insan kalibrasyonu bekliyor) |
| Ek deney: CNN dedektörü ilk eğitim (testte ölçülmedi) | `results/detector_cnn/` |

### Konum mikro F1 (150 test görüntüsü, IoU ≥ 0,5)

| Koşul | LLaVA v3 | LLaVA v4 | Qwen |
|---|---:|---:|---:|
| B0 (yalnız görüntü) | 0,001 | – | 0,024 |
| B3-oracle | 0,393 | – | 0,915 |
| B3-hough | 0,067 | 0,154 | 0,221 |
| K1 (yalnız dedektör) | 0,084 | 0,221 | 0,221 |

### Bilinen sorunlar

1. **Tekrar döngüsü.** Doğru geometri verilen LLaVA konum cevaplarının 150'de 56–63'ü yarıda kesildi. Kesilen 178 cevabın 175'inde model aynı kraterleri tekrar tekrar yazıyor (ortanca: verilen 21, farklı yazılan 10). Neden token sınırı değil, model davranışıdır. v3.1 pilotu (sınır 2048) bunu düzeltmedi. Tekrarsız duyarlılık analizi: `results/metrics/test_v3_tekrarsiz/` (B3-oracle F1 0,393 → 0,443; test kararları aynı). Qwen oracle cevaplarındaki kesilmenin nedeni ise token sınırıdır (150'de 56–60).
2. **İlk Hough profili zayıf.** v3'te kullanılan `results/geometry/hough.json`, `balanced` profilinden üretildi (test F1 0,084).
3. **124 basamaklı sayım.** v3 B0'da tek bir yanıt sayım ortalamasını bozuyor. Duyarlılık analizi: `results/metrics/test_v3_duyarlilik/`.
4. **Etiket tutarlılığı %41** (hedef %80).
5. **Sayım satırlarında** `summary.csv` P/R/F1 değerlerini 1,0 yazıyor; tanımsız (boş) olmalı.

---

## 2. Görevler

Roller README'deki dağılımla aynıdır.

### Öğrenci 3 — VLM ve deneyler (RTX 5090)

| # | İş | Bitti ölçütü | Ne zaman |
|---|---|---|---|
| 3.1 | v3.1 ayar dosyaları: konum token sınırı 768 → 2048, geometri metni 3 ondalık. **Ayrı dosyalar** (`configs/model_v31.yaml`, `configs/experiments_v31.yaml`, `large_arc` yolları). Eski ayarlar değişmez. | Testler geçiyor | ✅ Bitti |
| 3.2 | Pilot (10 görüntü) | Ayrıştırma ≥ %95; en yoğun pilot görüntüsünde B2-oracle listesi tam | ❌ Kapı geçilmedi |
| 3.3 | Ayarları dondur, commit kimliğini `PROGRESS.md`'ye yaz | Commit var | — İptal |
| 3.4 | Test, 14 koşul. Çıktı: **`results/predictions/test_v31/`** (eski klasörlerin üzerine yazılmaz). Öncelik: P1 = B0, B2-hough, B3-hough, B3-oracle, B3-corrupted; P2 = K2 (3 koşul); P3 = kalanlar | Her koşul 600/600, eksik ve kopya yok | — İptal |
| 3.5 | Gradio arayüzünü gerçek modelle bir kez çalıştırıp ekran görüntüsü al | Görüntü `docs/` altında | 12 Aralık |

### Öğrenci 1 — veri, metrik, istatistik ve metin

| # | İş | Bitti ölçütü | Ne zaman |
|---|---|---|---|
| 1.1 | Sayım satırlarındaki 1,0 hatasını düzelt | Testler geçiyor | 11 Aralık |
| 1.2 | v3 üzerinde grafik ve tabloların son kontrolü (v3.1 yok) | Makaledeki sayılar tablolarla aynı | 12 Aralık |
| 1.3 | 30 morfoloji cevabını elle puanla (`puanlama.html`, hakem puanları görülmeden) | `human_scores.csv`, kappa hesaplandı | 12 Aralık |
| 1.4 | `docs/EXPERIMENT_PROTOCOL.md` K9 sapma kaydı (aşağıdaki liste) | Eklendi | 12 Aralık |
| 1.5 | Makale: giriş, yöntem, veri | Taslak | 12 Aralık |

### Öğrenci 2 — dedektör ve geometri

| # | İş | Bitti ölçütü | Ne zaman |
|---|---|---|---|
| 2.1 | Dedektör bölümü: profil karşılaştırma tablosu (`results/metrics/ikincil/hough_profilleri.csv`), konum hatası, başarısızlık örnekleri | Makale bölümü | 12 Aralık |
| 2.2 | Hata analizi: küçük/büyük ve örtüşen kraterler (`*_subgroups.csv`) | Makale bölümü | 12 Aralık |
| 2.3 | İsteğe bağlı: 40 görüntü etiketle (CNN dedektörü ince ayarı, ayrı alternatif deney) | YOLO dışa aktarımı | yalnız 1–2 bittiyse |

### Ortak — 13 Aralık

- [ ] Sonuç, tartışma ve sınırlılıklar bölümleri
- [ ] `python -m pytest -q` geçiyor
- [ ] `annotations.json` ve `dataset_manifest.csv` SHA-256 özetleri `PROGRESS.md` ile aynı
- [ ] Danışman sapma listesini gördü
- [ ] Rapor, makale taslağı ve sunum teslim edildi

---

## 3. K9: raporda yazılacak sapmalar

1. LLaVA-LE ağırlıkları yayımlanmadı; temel `llava-hf/llava-1.5-13b-hf` (4 bit NF4) kullanıldı (İP2 B planı). LLaVA-LE'ye özgü iddialar ve hakem skoru karşılaştırması geri çekildi.
2. Öneri §2.10 ve §3.3'teki "ağırlıklar açık" ifadesi yanlış çıktı.
3. `large_arc` / `final` profil seçimi test sonuçlarına bakılarak yapıldı.
4. v3.1 (token sınırı 2048, 3 ondalıklı geometri) yalnız pilotta denendi. Ayrıştırma hatası 0/560, ancak en yoğun görüntüde liste tekrar döngüsüne girdi; test koşulmadı.
5. Test kümesi v1 prompt'larıyla da çalıştırılmıştı; o kayıtlar analizde kullanılmadı.
6. Etiketleme Roboflow'da kutu ile yapıldı (öneride CVAT/LabelMe).
7. Çıkarım RTX 5090'da yapıldı (öneride 8 GB dizüstü). LLaVA tepe VRAM 9,5 GB.
8. Qwen3-VL ve CNN dedektörü öneride yoktu; ayrı **ek deney** olarak verilir. Model adları olduğu gibi yazılır.
9. Morfoloji hakemi Qwen3-VL-8B; kanıt alanı boş kaldığı için isteme biçim notu eklendi (ölçütler aynı).

## 4. Bu sürümde yapılmayacaklar

- LLaVA-LE yeniden eğitimi: eğitim verisinde koordinat yok (81.864 cevapta 0), süre yetmiyor.
- Modele LoRA ince ayarı: önerideki koşul oluşmadı (model geometriyi kullanıyor).
- Modelin önüne ek LLM katmanı: öneride yok.

## 5. Dizin düzeni

```
app.py                 Gradio arayüzü
configs/               deney, model ve dedektör ayarları
data/                  görüntüler, etiketler, metadata
docs/                  protokol, rehberler, ilerleme, bu plan
experiments/           çalıştırılabilir deney betikleri
scripts/               run_5090.sh, run_v4.sh, run_qwen.sh
src/                   veri, görüntü işleme, VLM, değerlendirme, izleme
tests/
results/
  predictions/         model yanıtları (koşu başına klasör)
  metrics/             tablolar ve testler (ikincil/ = ek analizler)
  figures_vlm/         sonuç grafikleri
  geometry/, final_detector/, large_pilot/   deneylerin kullandığı geometri
  dedektor_gelistirme/ Hough ayar denemeleri
```

İlerleme paneli: `python src/izleme/izle.py <log_dizini>`

**Ek veri:** `data/ek_veri/` (dış etiketli setler ve etiketlenecek 80 görüntü; kaynaklar `docs/DIS_VERI_KAYNAKLARI.md`).

**Depoda olmayanlar:** model ağırlıkları, `logs/`.
