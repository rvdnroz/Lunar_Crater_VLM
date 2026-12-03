# İlerleme Kaydı

## 2026-12-02: Öğrenci 1

### D09: Pilot etiketleme

- **Görüntüler:** 10 pilot görüntü (`data/pilot`), test setiyle ortak karo yok. Etiketleme LabelMe ile, iki-üç düzeltme turunda yapıldı.
- **Yoğunluk:** Görüntü başına kesin krater sayısı ortalama 9,5, medyan 5,5 (aralık 1–37). Toplam 15 `crater_uncertain`. Plandaki "görüntü başına ~30 krater" varsayımı pilotta karşılanmadı; yoğunluk görüntüler arasında çok değişken.
- **Süre:** Ayrıntılı süre kaydı tutulmadı. Dosya kayıt saatlerine göre kaba tahmin: ilk tur ~15 dk, sonraki turlar ~10–20 dk (10 görüntü için). Elle etiketleme (özellikle çokgenle) 150 görüntü için çok uzun bulundu. Bu nedenle yöntem değiştirildi (K7).
- **Bulgular:**
  - Çokgen çizimleri daireye uydurulabildi, ama görüntü kenarına yaslanan çokgenlerde uydurma bozuldu (ör. ~1.700 px yarıçap).
  - Pilot dairelerinin bir kısmı 8 px eşiğinin altında kaldı. Eşik 8 px olarak korundu.

### D10 ve D14: Referans etiketler ve dondurma

- **Yöntem:** Yürütücü Roboflow arayüzünde kutuları elle çizdi; Auto Label kullanılmadı (K7). YOLO dışa aktarımı `data/annotations/roboflow/` klasöründe, dönüştürülmüş referans `data/annotations/annotations.json` dosyasında.
- **Referans:** 150 görüntü, **2.664 krater**. Görüntü başına ortalama 17,8, medyan 17,5 (aralık 2–42). Görülmemiş görüntülerde ortalama 16,6, görülmüşlerde 18,3. Çap yüzdelikleri: %10 = 10,5 px, %50 = 21 px, %90 = 65 px.
- **Alt grup payları (K4):** küçük (8–16 px) %32,8, örtüşen %61,7.
- **Oracle geometri:** Ayrı bir dosya yok. `annotations.json` ortak şemadadır ve `geometry_source = "oracle"` taşır, oracle koşulunda doğrudan kullanılır.
- **Dondurulan dosyalar (SHA-256):**

| Dosya | SHA-256 |
|---|---|
| `data/annotations/annotations.json` | `6577c563ccd3ad461a9857ad85c349a8a0e1b1eb6ddecaa3f63803966eb018ea` |
| `data/metadata/dataset_manifest.csv` | `d5c7c0d5d72572bbd1f9a5f7a3b00ad92d4e6e8fa755f7faacd59b46ee28ebac` |
| Roboflow dışa aktarımı (`moon_labels_yolo_all.zip`) | `f341de54a519bc0cfe4cda183e748cc9a8c1bb868c22baf925e89a7e15778868` |

Bu özetler değişirse etiketler dondurulduktan sonra değiştirilmiş demektir. Değerlendirme betiği her çalıştırmada referansın özetini `run_info.json` dosyasına yazar.

### D13: Robbins kataloğuyla çapraz kontrol (uygulanamadı, K6)

LUCID belgeleri (Hugging Face veri seti kartı ve arXiv 2603.24696) görüntülerin coğrafi konumlandırılması için yeterli bilgi vermiyor:

- Kaynak "LROC"; alet (WAC/NAC) belirtilmemiş. Çözünürlük 125 m/px.
- Harita projeksiyonu belirtilmemiş.
- Karo adındaki enlem/boylamın karonun merkezi mi köşesi mi olduğu belirtilmemiş.
- Belgeye göre karolar 1504×832 px ve "6×10" parçaya bölünüyor. Verideki adlar ise 5×12 düzen gösteriyor (`r00–r04`, `c00–c11`). 224 px'lik parçalar bu boyuta örtüşmesiz sığmadığı için parçalar arasında belirtilmemiş bir örtüşme ya da yeniden örnekleme olmalı.
- Karo merkezleri arasındaki aralık 2,7° × 4,5° (≈ 82 × 136 km), karo boyutu ise ≈ 104 × 188 km. Yani karolar birbirinin üstüne biniyor.

Bu yüzden bir parçanın konum belirsizliği onlarca km, bu da parça boyutundan (≈ 28 km) büyük. Katalogla krater düzeyinde karşılaştırma güvenilir değil. Karar K6 gereği D13 "uygulanamadı" olarak kaydedildi. Referansın güvenilirliği kör tekrar tutarlılığıyla (D12) değerlendirilir.

### Kararlar

Açık yöntem kararları (P01, P02, P06, P07'nin alt grup kısmı) `docs/EXPERIMENT_PROTOCOL.md` dosyasında K1–K8 olarak donduruldu.

### Değerlendirme hattı

`src/evaluation/run_evaluation.py`: JSONL model kayıtları + referans → `image_metrics.csv`, `summary.csv`, `confirmatory_tests.csv`, `subgroups.csv`, `run_info.json`. K1 (Hough) doğrudan değerlendirilir. Eksik kollar varsa ilgili testler atlanır ve raporlanır. Sentetik verilerle uçtan uca test edildi.

### D12 ve D30 araçları

- **Kör tekrar tutarlılığı:** `python -m src.dataset.agreement_report --repeat data/annotations/roboflow_repeat` komutu görüntü düzeyi tabloyu (`data/metadata/agreement_report.csv`), havuzlanmış tutarlılığı ve kaçırılan kraterlerin küçük krater payını üretir.
- **Grafik ve tablolar:** `python -m src.evaluation.report_figures` şunları üretir: `fig_main_metrics.png` (kol başına sayım MAE, F1, halüsinasyon, bootstrap GA), `fig_confirmatory.png` (metrik başına ayrı panelde 9 test), `fig_subgroups.png` ve `results_table.md`. Sentetik verilerle denendi; gerçek sonuçlar gelince yeniden üretilecek.

### Bekleyenler

- **D11–D12:** Kör tekrar. 30 görüntü, ayrı oturumda, elle ve Auto Label olmadan. Rapor: `python -m src.dataset.agreement_report --repeat data/annotations/roboflow_repeat`.
- **D21:** Kopyalama oranının merkez eşleşmesi tanımının ilk model çıktılarıyla kontrolü.
- **D23, D28, D30:** Öğrenci 2'nin Hough ve bozulmuş geometri dosyaları ile Öğrenci 3'ün JSONL kayıtları bekleniyor.
- **D29:** Rubrik taslağı hazır (`docs/MORPHOLOGY_RUBRIC.md`, `src/evaluation/rubric.py`). Öğrenci 3 onayı ve model cevapları bekleniyor.
