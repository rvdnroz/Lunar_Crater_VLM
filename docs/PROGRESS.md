# İlerleme Kaydı

## 2026-12-10 — Öğrenci 2

- Aynı 10 görüntüde V2 pilot profili mikro F1'i 0,093'ten 0,195'e, küçük krater eşleşmesini 1/44'ten 9/44'e çıkardı. Sayım MAE'si 5,1'den 4,3'e düştü. Profil 3× algılama ölçeği, Canny öncesi kapanış ve 0,87 kenar desteği eşiği kullanıyor.
- VLM karşılaştırması için 120 koşul girdisi ve 10 doğrudan K1 kaydı hazırlandı. Pilot ölçümleri, seçilen ayarlar ve yeniden üretim komutları [V2 pilot raporunda](../results/dedektor_gelistirme/pilot_v2/README.md).

## 2026-12-09 — Öğrenci 3 (VLM v1 → v2 → v3) ve Ortak Kontroller

- **Model kararı (§13 B-planı):** LLaVA-LE ağırlıklarına erişilemediği için temel `llava-hf/llava-1.5-13b-hf` (4-bit NF4, Colab GPU) modeli sabitlendi; `configs/model.yaml` içinde `model_version: "llava-1.5-13b-hf-v1"` olarak güncellendi.
- **Pilot doğrulama kapısı (K8) bulguları ve prompt evrimi:**
  - **v1 (`v1.0`, Türkçe prompt):** 10 pilot × 14 koşul tamamlandı; ancak İngilizce ağırlıklı `llava-1.5-13b-hf` Türkçe promptları tekrar edip 64 token sınırında kesildiği için özellikle `count` sorusunda %80–100 `json_error` oluştu.
  - **v2 (`v2.0`, İngilizce somut örnekli JSON prompt, `count` 128 token):** 523/560 pilot sorgusunda ayrıştırma hatası **%0,0'a** düştü; ancak model şemadaki somut örnek sayıları (`{"count": 5}` ve `0.25, 0.42, 0.08`) aynen kopyaladı.
  - **v3 (`v3.0`, İngilizce tip yer tutuculu JSON prompt):** Somut örnek sayılar `<integer>` ve `<float>` yer tutucularıyla değiştirildi. 3 görüntülük `pilot_v3_smoke` (`B0-v3`, `B2-oracle-v3`) sonucunda **24/24 ilk denemede `ok`** alındı, şema kopyalama tamamen kayboldu ve `B2-oracle-v3` 3/3 görüntüde tam sayım (`2, 4, 6`) ile tam konumları üretti.
- **Nihai deney durumu:** `scripts/colab_run.sh` üzerinden tam `pilot_v3` (560 soru) ve `test_v3` (8.400 soru) koşusu başlatıldı; eski `v1` ve `v2` ham çıktıları korunuyor.
- **D11–D12 (Kör tekrar tutarlılık kontrolü):** 30 görüntü için `data/annotations/labelme_repeat/` ve `data/metadata/agreement_report.csv` incelendi. İlk tur 482 krater, kör tekrar 365 krater, IoU ≥ 0,5 eşleşen **172 krater** → havuzlanmış tutarlılık **%40,6** (görüntü ortalaması %43,3, medyan %41,3; aralık %0–%83,3). İlk turda eşleşmeyen 310 kraterin **110'u (%35,5)** küçük krater (`8–16 px`). %80 hedefi karşılanamadığı için (Roboflow kutu vs. LabelMe daire araç farkı ve küçük/silik krater belirsizliği dahil) bulgu şeffaf sınırlılık olarak kaydedildi ve danışman değerlendirmesine bırakıldı.
- **Gradio prototipi (M26–M29):** `app.py` boş aday (0 Hough adayı), geçersiz/boş dosya ve B0–B3 karşılaştırma uç durumları birim testleriyle doğrulandı (`tests/test_experiment_runner.py`).
- **Bekleyenler:** `pilot_v3` ve `test_v3` Colab çıktılarının yerele alınması, nihai değerlendirme ve 9 doğrulayıcı test (D23, D28, D30), morfoloji hakem değerlendirmesi (D29, M25), temiz ortam testi (M30).

## 2026-12-03 — Öğrenci 2

- **V01–V05:** OpenCV 4.14.0 ve ortak görüntü okuyucusuyla 10 pilot PNG işlendi. Gri tonlama, CLAHE, Gauss filtresi, Canny ve 3×3 eliptik çekirdekle morfolojik kapanış uygulandı.
- Kapanışı Canny sonrasında uygulayınca çıktıdaki medyan bağlı kenar bileşeni sayısı 37, önce uygulayınca 176 oldu (8-komşuluk). Medyan kenar pikseli payları sırasıyla %21,77 ve %17,85. Kenar sürekliliği için pilot varsayılanı Canny sonrası kapanış olarak seçildi. Dedektör başarısı ve ayarların sabitlenmesi V07/V11 karşılaştırmasında ele alınacak.
- Her iki sıra için görüntü başına beş ara PNG ve parametre kaydı doğrulandı. Çıktılar `results/dedektor_gelistirme/preprocessing/pilot/` ve `results/dedektor_gelistirme/preprocessing/pilot_before_canny/` altında. Çalıştırma komutları README'de.
- **V06–V11:** 10 pilot görüntü ve LabelMe referansı kullanıldı. Çapı 8 px altındaki etiketler ve `crater_uncertain` birincil ölçüm dışında tutuldu. Kesin referans sayısı 78. Nihai test görüntüleri ve etiketleri kullanılmadı.
- Klasik gradyan Hough denemesinde geniş aralık ve iki yarıçap bandı çok sayıda eşleşmeyen aday üretti. Son karşılaştırmada OpenCV `HOUGH_GRADIENT_ALT` kullanıldı. Eşleme, Öğrenci 1'in Macar eşleştirmesi ve IoU ≥ 0,5 kuralıyla yapıldı. Konum hatası, eşleşen çiftlerin piksel cinsinden ortalama Öklid merkez uzaklığıdır.
- Mikro F1 ile sıralanan üç profil: `balanced` 0,0930 (4,06 px), `conservative` 0,0870 (4,15 px), `sensitive` 0,0642 (4,36 px). Eşit F1 için önce daha düşük merkez hatası, ardından profil adı kullanılır. `balanced` dedektör ayar dosyasında seçildi. 51 adayın 6'sı referansla eşleşti, 72 referans kaçırıldı.
- Küçük kraterlerin 1/44'ü, örtüşenlerin 1/6'sı eşleşti. Dönüştürülebilen 14 belirsiz/silik etiketten hiçbiri eşleşmedi. Örneğin `N06.900_E26.000_r00_c00` görüntüsünde yaklaşık (170, 11) merkezli küçük krater kaçırıldı ve yaklaşık (31, 194) konumunda eşleşmeyen aday üretildi. Ayrıntılar `results/dedektor_gelistirme/hough_pilot/error_cases.csv` dosyasında.
- Kenar güveni, görünür çember çevresinin ham Canny kenarlarına 1,5 px içinde kalan payıdır. IoU ≥ 0,75 olan yinelenen çiftlerde desteği yüksek aday tutulur. En yakın komşu uzaklığı filtrelenmiş aday merkezleri arasında ölçülür ve tek aday için `null` kaydedilir.
- **Aday toplamları (TP / FP / FN / toplam):** `balanced` 6/45/72/51, `conservative` 4/10/74/14, `sensitive` 7/133/71/140. Mikro precision, recall ve F1 ile birlikte `results/dedektor_gelistirme/hough_pilot/comparison.csv` dosyasında kayıtlı.
- **V12–V16:** Üç kaynağın ortak geometri JSON'u, normalize metni ve çember/merkez/kimlik işaretli görüntüsü 10 pilot için üretildi. Oracle ve Hough aynı koordinat sisteminde tutuldu. Bozulmuş kayıt oracle kimliklerini ve aday sayısını korudu.
- **Bozulma ayarı:** Görüntüye özgü PCG64 akışı (`seed: 2209` ve görüntü kimliğinin SHA-256 özeti). Açı tekdüze 0–2π, merkez kaydırması oracle yarıçapının 1,1–1,5 katı, yarıçap çarpanı 0,45–0,65 aralığında tekdüze. Merkez piksel sınırına kırpılır, çember görüntü kenarını aşabilir. Ayarlar pilot sonrasında `configs/detector.yaml` dosyasına kaydedildi.
- Pilot geometri mikro F1 sırası oracle 1,000, Hough 0,093, bozulmuş 0,000. Bu ölçüm geometrik eşleşmeye aittir. Bozulmuş girdi oracle aday sayısını taşıdığı için sayım sonucu değerlendirilirken bu özellik dikkate alınacak. P04 kapsamındaki kopyalama ölçütü kararı açık.
- **V17–V22:** 896×672 px B3 mozaiği oluşturuldu. Ham görüntü sol panele en-boy oranı korunarak yerleşir. Sağda yarıçapa göre ilk üç adayın 1,5r ve 3r yarı genişlikli, 224×224 px işaretli kırpımları bulunur. Görüntü dışı alanlar ve boş hücreler siyah kalır. Geometri metni tüm adayları içerir. Orijinal ve mozaik kutuları, görünür alan ve çift yönlü afin dönüşümler JSON'a kaydedilir.
- 10 pilot görüntü için oracle, Hough ve bozulmuş kaynaklı B1/B2/B3 girdileri ile Hough B3-T girdileri (`results/dedektor_gelistirme/vision_pilot/` altında toplam 100 girdi, 30 mozaik) üretildi. K1 sayım ve konumda tüm Hough adaylarını, boyutta en büyük üç adayı kullanır. Pilot K1 için 10 çıktı kaydı ve 30 soru düzeyi metrik satırı üretildi.
- **Doğrulama:** 71 test geçti. Üç geometri kaynağında kenar kırpımı, çift yönlü dönüşüm, koşul sözleşmeleri, boş aday ve K1 en büyük üç aday kuralı kontrol edildi. B3/B3-T karşılaştırması kırpımlarla birlikte görsel işaretlerin sunum biçimini de değiştirir. Pilot mozaik düzeninin VLM ile doğrulanması entegrasyon aşamasında yapılacak.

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

## 2026-12-10 — v3 Colab koşusu kaybedildi, RTX 5090'a geçiş (dal `AI`)

- v3 smoke (T4, Colab) 24/24 `parse ok`; `B0-v3` count her 3 görüntüde `10`. Kanıt: `results/predictions/pilot_v3_smoke/`.
- Tam hat T4'te başlatıldı (job `20261209-142541`). Pilot ve `test_v3` Grup A tamamlandı, ancak runtime 2026-12-09 ~23:35'te koptu. Ham kayıtlar Drive'a
  yüklenmeden kayboldu. Elde yalnızca ekran özeti var: `results/logs/colab_t4_20261209/progress_lost_run.txt`.
- Karar: `pilot_v3` ve `test_v3` RTX 5090'da yeniden çalıştırılacak. Betik: `scripts/run_5090.sh`; rehber: `docs/RTX5090_GUIDE.md`; durum: `docs/DEVAM_NOTLARI.md`.
- `scripts/colab_run.sh` ve `COLAB_GUIDE.md` içinde `report_figures --metrics` bayrağı hatalı (doğrusu `--tables`); `scripts/run_5090.sh` düzeltilmiş.

## 2026-12-10 — v3 pilot ve test RTX 5090'da tamamlandı

- Hat `bash scripts/run_5090.sh` ile uçtan uca bitti (çıkış kodu 0, 19:31). Günlük: `results/logs/5090/run_20261210-124023.log`. `configs/`, `src/`, `experiments/` değişmedi.
- `test_v3`: 14 koşul x 600 = 8.400 kayıt, `missing=0`. 23 yanıt yeniden denemeden sonra da başarısız (kabul ölçütü `fail=0` sağlanmadı). Kanıt: `results/predictions/test_v3/`.
- Konum mikro F1: B2/B3-oracle 0.38–0.39, K2-oracle 0.355, Hough koşulları 0.056–0.067, K1 0.084, B0 0.001.
- Doğrulayıcı testler: H1a–H1d, H2b, H3a, H3c reddedildi; H2a, H3b reddedilmedi. Kanıt: `results/metrics/test_v3/confirmatory_tests.csv`.
- **Açık sorun:** `B0-v3` count, `S17.400_W14.500_r02_c05` için 124 basamaklı sayı üretti ve regex ayrıştırıcı kabul etti. B0 sayım MAE, H1a/H1c fark tahmini ve güven aralığı, `fig_main_metrics.png` sayım paneli kullanılamaz. Duyarlılık analizi gerekli.
- **Açık sorun:** Bozulmuş geometri krater sayısını değiştirmiyor; H3b (sayım) tasarım gereği fark gösteremiyor.
- Ölçümler tek GPU'da (RTX 5090), commit `db8f9bf`.

## 2026-12-11 — v4 (yeni dedektör) tamamlandı, Qwen3-VL ek deneyi sürüyor

- v4: `large_arc` dedektörüyle 5 Hough koşulu, 3.000 soru (1 şema hatası), 9 koşul v3'ten alındı. Kanıt: `results/predictions/test_v4/`, `results/metrics/test_v4/`.
- Konum mikro F1 (v3 -> v4): B2-hough 0.056 -> 0.151, B3-hough 0.067 -> 0.154, K1 0.084 -> 0.221. Model yine dedektörün altında. H2b artık reddedilmiyor.
- Kod: commit `db8f9bf` + `origin/main` 9063ab7 dosyaları (henüz commit edilmedi). Sonraki Qwen dosyaları da commit edilmedi.
- LLaVA ağırlıkları disk alanı için silindi (v3/v4'ü yeniden üretmek için `llava-hf/llava-1.5-13b-hf` tekrar indirilmeli).

## 2026-12-11 — Qwen3-VL-8B testi tamamlandı (ek deney, ön kayıt dışı)

- Koşu 07:07 (+03) çıkış kodu 0 ile bitti. 14 koşul × 600 kayıt, eksik 0, başarısız 25/8400 (yeniden denemeden sonra). "Başarısız = 0" ölçütü sağlanmadı.
- Konum mikro F1: B0 0,024; B1-oracle 0,011; B3-oracle 0,915; K2-oracle 0,915; B3-hough 0,221; K2-hough 0,221; K1 0,221.
- Kopyalama oranı 0,996–1,000. Görüntülü (B3) ve görüntüsüz (K2) konum F1 aynı: konum başarısı geometri metnini kopyalamaktan geliyor.
- Sayım MAE: B0 12,51; B1-oracle 2,72 (yalnız işaretli görüntü); B3-oracle 1,31; K2-oracle 0,76.
- Halüsinasyonlu görüntü payı: B0 0,427; B2-hough 0,927; B3-hough 0,967. H2a/H2b reddedildi ama fark hipotezin ters yönünde (geometri halüsinasyonu artırıyor).
- H1a reddedilemedi; H1b, H1c, H1d, H3a, H3b, H3c reddedildi.
- Kanıt: `results/metrics/test_qwen/`, `results/predictions/test_qwen/`, `results/logs/test_qwen/`, `results/figures_vlm/qwen/`.

## 2026-12-11 — CNN krater dedektörü, ilk eğitim (sonradan yapılan iyileştirme, ön kayıt dışı)

- Faster R-CNN ResNet50-FPN v2 (torchvision, COCO başlangıç). Veri: Robbins 1968 + elle etiketli 487 görüntü (açık veri), doğrulama 222. Test görüntüleri kullanılmadı; test üzerinde henüz ölçüm yok.
- Doğrulama (açık veri) daire F1 0,724. Pilot (10 görüntü) F1 0,22; yarıçap katsayısı 0,65 ile 0,43 (katsayı pilotta seçildi, iyimser). Aynı pilotta Hough large_arc 0,527 (Hough pilotta ayarlanmıştı).
- Not: Robbins karoları coğrafi olarak test bölgeleriyle örtüşebilir; bu denetlenmedi.
- Kanıt: `experiments/train_detector.py`, `results/detector_cnn/`, `logs/det/run.log`.
- Etiketlenecek 80 geliştirme görüntüsü: `~/Desktop/krater_etiketleme/parca_{1,2}` (`experiments/select_labeling.py`).

## 2026-12-11 — Öneride sözü verilen ikincil analizler (kapsam içi, yeni VLM koşusu yok)

- Yumuşak eşleşme (§2.7) üç deney için hesaplandı. Ana desen değişmedi; LLaVA v3 konum F1: B3-oracle 0,371, B3-hough 0,034, K1 0,037. H1b/H1d yumuşak eşleşmede de anlamlı (keşfedici). Kanıt: `results/metrics/ikincil/*_yumusak_*.csv`, `experiments/extra_analyses.py`.
- Alt gruplar (İP5, küçük/büyük, örtüşen/yalnız): `results/metrics/ikincil/*_subgroups.csv`.
- Süre ve bellek (İP2): `results/metrics/ikincil/sure_bellek.csv` (LLaVA 4bit tepe VRAM 9,5 GB; Qwen 6,7 GB).
- Hough profilleri (İP3, 3 pilot parametre kümesi + 2 test profili): `results/metrics/ikincil/hough_profilleri.csv`.
- Örnek şekli (referans krater sayısının %20/50/80 sırasındaki görüntüler): `results/metrics/ikincil/ornek_sekil.png`.
- D29 morfoloji hakemi: 2100 LLaVA v3 cevabı Qwen3-VL-8B ile puanlanıyor (rubrik v1.0). Sapma: hakem kanıt verildiği hâlde `kanit_tutarliligi` alanını null bıraktığı için isteme biçim notu eklendi (`experiments/run_judge.py`); rubrik ölçütleri aynı. Hakem model seçimi için Öğrenci 3 onayı alınmadı.
- İnsan kalibrasyonu sayfası: `~/Desktop/krater_etiketleme/hakem_kontrol/puanlama.html` (bekliyor).

## 2026-12-11 — D29 hakem puanlaması tamamlandı (kalibrasyon bekliyor)

- 2100/2100 cevap puanlandı, hakem hatası 0, boş cevap 0. Görsel doğruluk (0–2): B0 0,99; B3-oracle 1,09; K2-oracle 1,05; B3-hough 0,15.
- "Uydurmadan kaçınma" 1,6–2,0 aralığında sıkışık. "Kanıtla tutarlılık" oracle'da 1,8–1,95, Hough ve bozulmuşta 0,3–0,5: hakem kanıtla tutarlılığı referansa uygunlukla karıştırıyor olabilir (doğrulanmadı).
- İnsan kalibrasyonu yapılmadan bu puanlar raporda kullanılmaz. Kanıt: `results/metrics/test_v3/morphology_summary.csv`, `results/metrics/test_v3/judge/`.

## 2026-12-11 — Ek veri depoya eklendi

- `data/ek_veri/`: 767 el etiketli, 3.000 Robbins görüntüsü, 80 etiketsiz görüntü. Kaynak ve lisans: `docs/DIS_VERI_KAYNAKLARI.md`.
- Dedektör betikleri artık bu klasörü okur.

## 2026-12-11 — v3.1 pilotu: kapı geçilmedi, test koşulmadı

- Kod ve ayarlar: commit `52ed061`. Kayıtlar: `results/predictions/pilot_v31/`.
- 560/560 kayıt, ayrıştırma hatası 0.
- En yoğun pilot görüntüsü (29 krater), B2-oracle: 68 öğe yazıldı, 13'ü farklı, liste kapanmadı.
- test_v3 teşhisi: B2/B3/K2-oracle'da kesilen 178 konum cevabının 175'i tekrar döngüsü. Önceki "token sınırı" açıklaması yanlıştı.
- Karar: asıl sonuç v3.

## 2026-12-11 — Tekrarsız duyarlılık analizi

- `experiments/dedup_sensitivity.py`, `results/metrics/test_v3_tekrarsiz/`. 3.750 birebir tekrar silindi.
- B3-oracle F1 0,393 → 0,443; 9 doğrulayıcı testte karar aynı. Rapor notu: `docs/ARA_RAPOR_v3.md`.

## 2026-12-11 — Görev 1.1: sayım satırlarındaki P/R/F1 hatası düzeltildi

- Sorun: `summary.csv` sayım satırlarında üç hata vardı. (1) VLM kollarında P/R/F1 = 1,0: NaN tp/fp/fn toplanınca 0 oluyor, "iki küme boş" kuralı 1,0 veriyordu. (2) K1-hough sayım satırında P boş, R/F1 = 0,0: `evaluate_k1` eşleşme alanlarını silmiyordu. (3) `hallucination_any_share` = 0,0: `None` → `False`.
- Düzeltme: `summarize()` tp/fp/fn'si tanımsız satırları mikro toplama katmıyor (hiç yoksa ya da girdi boşsa NaN); halüsinasyon payı yalnız tanımlı satırlardan. `pooled_hallucination_rate` NaN satırları atlıyor (karışık gruplarda sonuç artık NaN'a dönmüyor). Sayım satırı temizliği `_count_only()` ile VLM ve K1 için ortak. Konum satırlarında "iki küme boş = 1,0" kuralı aynen korunuyor.
- Etki: hipotez testleri (`count_abs_error`, konum F1), alt gruplar ve `arm_metrics_ci.csv` değişmez.
- Güncellenen çıktılar (12 dosya): `results/metrics/{test_v3,test_v4,test_qwen}/{summary,image_metrics}.csv` ve `results/metrics/ikincil/*_summary.csv` (6). Girdilerin SHA-256 özetleri `run_info.json` ile doğrulandı (CRLF normalleştirilerek).
  - `summary.csv` ve `ikincil/*_summary.csv`: düzeltilmiş kodla yeniden üretildi; git diff'inde her dosyada yalnız 29 sayım satırı değişti (116 hücre).
  - `image_metrics.csv`: yeniden üretim, bu Windows ortamında bazı konum/boyut satırlarında son ondalık basamakta farklı yuvarlama verdi (ör. `mean_iou` …645 → …646; numpy/scipy sürüm farkı). Bu gürültüyü commit etmemek için dosyalar git'teki orijinalden başlatılıp yalnız 150 K1 sayım satırının eşleşme alanları boşaltıldı; diğer satırlar bayt bayt orijinal. Sonuç, yeniden üretimle sayısal olarak aynı (rtol 1e-12).
- Ek bulgu: `tests/test_experiment_runner.py` her çalıştığında gerçek `results/logs/pilot_v3/run_summary_pilot.json` kaydının üzerine yazıyordu (`logs_dir` ayardan geliyordu). Test artık `logs_dir`'i tmp'ye yönlendiren bir ayar kopyası kullanıyor; üretim koduna dokunulmadı. Üzerine yazılan kayıt git'ten geri yüklendi.
- Testler: `test_summarize_count_rows_are_undefined` (karışık grup dahil), `test_pooled_hallucination_rate_skips_nan`, `test_end_to_end` genişletildi; ilk ikisi eski kodda başarısız. Tüm paket 94/94 geçti ve çalışma ağacında yan etki bırakmıyor (Windows, Python 3.13; opencv geçici venv'e kuruldu, Unix'e özgü `resource` modülü yalnız test sırasında taklit edildi).
- Kanıt: `src/evaluation/metrics.py` (`summarize`, `pooled_hallucination_rate`), `src/evaluation/run_evaluation.py` (`_count_only`), `tests/test_evaluation.py`, `tests/test_run_evaluation.py`, `tests/test_experiment_runner.py`.

## 2026-12-11 — Görev 1.4: K9 sapma kaydı protokole eklendi

- `PLAN_13_ARALIK.md` §3'teki 9 madde değiştirilmeden `docs/EXPERIMENT_PROTOCOL.md` dosyasına "K9: raporda yazılacak sapmalar" başlığıyla eklendi. K1–K8 değişmedi.
- Kanıt: `docs/EXPERIMENT_PROTOCOL.md` §K9.

## 2026-12-11 — Görev 1.3: morfoloji hakemi insan kalibrasyonu

- Öğrenci 1, 30 cevabı (`human_scores_template.csv`, seed 2209) hakem puanlarını görmeden puanladı. Puanlama sayfası yeniden üretildi (`~/Desktop/krater_etiketleme/hakem_kontrol/puanlama.html`; Türkçe çeviri ve isteğe bağlı referans/kanıt daireleri eklendi, hakem puanları ve koşul adları sayfada yok).
- Sonuç (`rubric.calibration_table`): görsel doğruluk n=30, kesin uyum 0,533, ağırlıklı κ −0,049; kanıt tutarlılığı n=27, 0,222, κ −0,157; uydurmadan kaçınma n=30, 0,167, κ 0,053. Üç boyut da rubrik §5 eşiğinin (0,40) altında.
- Uyuşmazlığın yönü: uydurmadan kaçınmada hakem ortalaması 1,73, insan 0,90; görsel doğrulukta hakem 0,60, insan 0,97; kanıt tutarlılığında hakem 0/2 uçlarında, insan çoğunlukla 1.
- Karar (Öğrenci 1): morfoloji sonuçlarında hakem puanları kullanılacak.
- Kanıt: `results/metrics/test_v3/judge/human_scores.csv`, `results/metrics/test_v3/morphology_calibration.csv`. `morphology_scores.csv` ve `morphology_summary.csv` değişmedi.

## 2026-12-11 — Uzak dalla birleştirme sonrası uyum (Öğrenci 1)

- Öğrenci 1 değişiklikleri `f90fbbf`, `e8764e1`, `117f83d` üzerine rebase edildi; çakışma yalnız bu dosyadaydı (iki tarafın kayıtları da korundu).
- K9 madde 4, planın güncel metniyle değiştirildi (v3.1 yalnız pilotta denendi, test koşulmadı). K9 artık `PLAN_13_ARALIK.md` §3 ile birebir aynı.
- `results/metrics/test_v3_tekrarsiz/`: 1.1 düzeltmesi uygulandı. `summary.csv` düzeltilmiş kodla aynı tekrarsız girdilerden yeniden üretildi (yalnız 29 sayım satırı değişti); `image_metrics.csv`'de yalnız 150 K1 sayım satırı düzeltildi, diğer satırlar bayt bayt orijinal. Doğrulayıcı testler ve alt gruplar değişmedi.
