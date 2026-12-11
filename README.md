# Lunar Crater VLM

**Ay Yüzeyindeki Kraterlerin Görüntü-Dil Modelleriyle Analizi: Geometrik Kanıtla Desteklenen Görsel Muhakeme**

TÜBİTAK 2209-A | Bilgisayar Mühendisliği | 3 öğrenci ve akademik danışman

**Proje durumu (2026-12-03):**

- **Veri, referans etiketler ve değerlendirme (Öğrenci 1):** Hazır ve testli.
- **Görüntü işleme (Öğrenci 2) ve VLM deneyleri (Öğrenci 3):** Geliştiriliyor.
- **Deney sonuçları:** Henüz yok.

Güncel durum ve kayıtlar için [docs/PROGRESS.md](docs/PROGRESS.md), dondurulmuş yöntem kararları için [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) dosyasına bakın.

## 1. Proje hakkında

Bu araştırma, Ay yüzeyi görüntülerindeki kraterlerin sayımı, konumlandırılması, boyutlandırılması ve morfolojik açıklanmasında görüntü-dil modellerinin (Vision-Language Models, VLM) performansını incelemektedir. Temel araştırma sorusu, klasik görüntü işleme yöntemleriyle elde edilen geometrik kanıtların LLaVA-LE modelinin yanıt doğruluğunu artırıp artırmadığıdır.

LLaVA-v1.5-13B tabanlı LLaVA-LE'nin yayımlanmış ağırlıkları kullanılacaktır. Birincil kapsam yeni model mimarisi geliştirmek veya sıfırdan model eğitmek değildir. Makale yazımı bu deponun başlangıç teknik kapsamına dahil değildir.

### Araştırma hipotezleri

- **H1:** Geometrik kanıt sayım MAE değerini azaltır ve konum F1 değerini artırır.
- **H2:** Geometrik kanıt referans etiketlerle eşleşmeyen krater bildirme oranını azaltır.
- **H3:** Geometri kalitesi düştükçe performans kazancı azalır.

Bu hipotezler deneylerle sınanacaktır; olumlu sonuç elde edilmesi bir tamamlanma şartı değildir.

## 2. Sistem mimarisi

```mermaid
flowchart TD
    A[LUCID görüntüleri] --> B[Manuel referans etiketleri]
    A --> C[Canny / Hough / Morfoloji]
    B --> D[Oracle geometri]
    B --> E[Bozulmuş geometri]
    C --> F[Hough geometri]
    A --> G[Deney koşulları ve girdi üretimi]
    D --> G
    E --> G
    F --> G
    G --> H[LLaVA-LE çıkarımı]
    H --> I[Yanıt ayrıştırma]
    F --> J[K1 dedektör kontrolü]
    B --> K[Geometrik değerlendirme]
    I --> K
    J --> K
    K --> L[İstatistiksel analiz ve sonuçlar]
    G --> M[Gradio prototipi]
    H --> M
```

Görüntü işleme hattı krater adaylarının merkezini, yarıçapını, kenar güvenini ve komşuluk bilgilerini üretir. Geometrik kanıt modele işaretli görüntü, yapılandırılmış metin veya çok ölçekli kırpım mozaiği olarak sunulur. Model yanıtları referans etiketlerle karşılaştırılır.

## 3. Veri ve deney tasarımı

- Veri kaynağı: LUCID veri seti (Hugging Face `pcvlab/lucid`, CC BY 4.0). Görüntüler 224×224 px, 125 m/px. Krater yoğunluğu ve aydınlatmaya göre katmanlı seçim yapıldı (`data/metadata/dataset_manifest.csv`).
- Pilot: 10 görüntü; parametre ve prompt ayarlaması için nihai testten ayrı tutulur.
- Nihai değerlendirme: 150 görüntü. Proje yürütücüsü kraterleri Roboflow'da kutuyla elle etiketledi ve kutular daireye çevrildi: 2.664 krater, çap ≥ 8 px ([docs/ANNOTATION_GUIDE.md](docs/ANNOTATION_GUIDE.md)).
- Tutarlılık: en az 30 görüntünün aynı etiketleyici tarafından kör tekrar etiketlenmesi; IoU ≥ 0,5 ile en az %80 eşleşme hedefi.
- Robbins kataloğuyla çapraz kontrol: uygulanamadı. LUCID parçalarının coğrafi konumu belgelenmemiş (K6, PROGRESS D13).
- Eğitim/test örtüşmesi: 150 görüntünün 50'si LLaVA-LE eğitiminde görülmemiş, 100'ü görülmüş olarak işaretlendi (manifestteki `seen_in_training` sütunu). Sonuçlar iki grup için ayrıca raporlanabilir.

| Koşul | Girdi | Geometri | Yanıt hedefi |
|---|---|---|---:|
| B0 | Ham görüntü | Yok | 600 |
| B1 | İşaretli görüntü | Oracle, Hough, bozulmuş | 1800 |
| B2 | Ham görüntü + metinsel geometri | Oracle, Hough, bozulmuş | 1800 |
| B3 | Ham görüntü + işaretli kırpımlar + metin | Oracle, Hough, bozulmuş | 1800 |
| B3-T | İşaretli tam görüntü + metin | Hough | 600 |
| K1 | Yalnızca dedektör; VLM yok | Hough | 0 |
| K2 | Yalnızca metinsel geometri | Oracle, Hough, bozulmuş | 1800 |
| **Toplam** | **14 VLM çalıştırması** | | **8400** |

Her VLM çalıştırması aynı 150 görüntüye dört soru türü (sayım, konum, boyut, morfoloji) uygular. K1 geometrik çıktıları doğrudan hesaplar. Yeniden sorgulamalar ek model çağrısı oluşturabilir. K2 görüntüsüz çalışmazsa sabit nötr görüntü kullanımı pilotta doğrulanır ve sınırlılık kaydedilir.

## 4. Hedef proje dizini

Aşağıdaki dosyalar ve klasörler oluşturulacaktır. `PROJECT_PLAN.md` ayrıntılı iş bölümü ve görev takibinin ana kaynağıdır.

```text
lunar-crater-vlm/
├── PROJECT_PLAN.md
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── model.yaml
│   ├── detector.yaml
│   └── experiments.yaml
├── data/
│   ├── raw/
│   ├── pilot/
│   ├── images/
│   ├── annotations/
│   └── metadata/
├── src/
│   ├── dataset/
│   │   ├── loader.py
│   │   ├── sampling.py
│   │   └── annotation_utils.py
│   ├── vision/
│   │   ├── preprocessing.py
│   │   ├── crater_detector.py
│   │   ├── geometry_generator.py
│   │   ├── geometry_corruption.py
│   │   ├── visual_marker.py
│   │   └── multiscale_crop.py
│   ├── vlm/
│   │   ├── model_loader.py
│   │   ├── inference.py
│   │   ├── prompts.py
│   │   └── response_parser.py
│   └── evaluation/
│       ├── circle_iou.py
│       ├── matching.py
│       ├── metrics.py
│       └── statistical_analysis.py
├── experiments/
│   ├── experiment_runner.py
│   ├── conditions.py
│   └── checkpoint.py
├── results/
│   ├── predictions/
│   ├── geometry/
│   ├── metrics/
│   ├── figures/
│   └── logs/
├── tests/
├── docs/
│   ├── ANNOTATION_GUIDE.md
│   ├── EXPERIMENT_PROTOCOL.md
│   └── PROGRESS.md
└── app.py
```

### Dosya ve modül sorumlulukları

| Yol | İşlev | Sorumlu |
|---|---|---|
| `README.md` | Proje tanıtımı, mimari ve kullanım rehberi | Ortak |
| `PROJECT_PLAN.md` | Görev kodları, takvim ve tamamlanma ölçütleri | Ortak |
| `requirements.txt` | Pilotla doğrulanan Python bağımlılıkları | Ortak |
| `.gitignore` | Veri, ağırlık, ortam ve gizli bilgilerin Git dışında tutulması | Ortak |
| `configs/model.yaml` | Model yolu, nicemleme, cihaz ve üretim ayarları | Ö3 |
| `configs/detector.yaml` | Canny, Hough, morfoloji ve aday eleme ayarları | Ö2 |
| `configs/experiments.yaml` | Koşullar, kaynaklar, manifest ve deney ayarları | Ö3 / ortak |
| `src/dataset/loader.py` | Görüntü ve metadata yükleme | Ö1 |
| `src/dataset/sampling.py` | Katmanlı örnekleme, pilot/test ayrımı | Ö1 |
| `src/dataset/annotation_utils.py` | Etiket dönüşümü ve şema doğrulama | Ö1 |
| `src/dataset/lucid.py` | LUCID'den görüntü havuzu ve seçim | Ö1 |
| `src/dataset/annotation_qc.py` | Etiket kalite kontrolü ve bindirme görselleri | Ö1 |
| `src/dataset/import_yolo.py` | Roboflow YOLO kutularını referans dairelerine çevirme | Ö1 |
| `src/dataset/export_coco.py` | LabelMe daireleri → COCO (Roboflow'a yükleme) | Ö1 |
| `src/dataset/agreement_report.py` | Kör tekrar tutarlılık raporu | Ö1 |
| `src/vision/preprocessing.py` | Gri tonlama, kontrast, filtreleme ve morfoloji | Ö2 |
| `src/vision/crater_detector.py` | Canny/Hough aday tespiti ve tekrar eleme | Ö2 |
| `src/vision/geometry_generator.py` | Aday geometrisi ve yapılandırılmış metin | Ö2 |
| `src/vision/geometry_corruption.py` | Kontrollü geometri bozulması | Ö2 |
| `src/vision/visual_marker.py` | Adayların görüntü üzerinde işaretlenmesi | Ö2 |
| `src/vision/multiscale_crop.py` | Kırpım, mozaik ve koordinat dönüşümleri | Ö2 |
| `src/vlm/model_loader.py` | Model yükleme, nicemleme ve cihaz yönetimi | Ö3 |
| `src/vlm/inference.py` | Model çıkarımı ve kaynak ölçümü | Ö3 |
| `src/vlm/prompts.py` | Dört sabit soru şablonu | Ö3 |
| `src/vlm/response_parser.py` | JSON, regex yedeği ve şema kontrolü | Ö3 |
| `src/evaluation/circle_iou.py` | Analitik daire IoU | Ö1 |
| `src/evaluation/matching.py` | Bire bir ve yumuşak eşleştirme | Ö1 |
| `src/evaluation/metrics.py` | Geometrik performans metrikleri | Ö1 |
| `src/evaluation/statistical_analysis.py` | Eşleştirilmiş testler ve güven aralıkları | Ö1 |
| `src/evaluation/run_evaluation.py` | JSONL kayıtlarından uçtan uca değerlendirme | Ö1 |
| `src/evaluation/report_figures.py` | Sonuç grafikleri ve tablosu | Ö1 |
| `src/evaluation/rubric.py` | Morfoloji hakem istekleri ve puan özeti | Ö1 |
| `experiments/conditions.py` | B0–B3, B3-T, K1, K2 girdi yönlendirmesi | Ö3 / Ö2 |
| `experiments/experiment_runner.py` | Toplu deney otomasyonu | Ö3 |
| `experiments/checkpoint.py` | Kesintiden devam ve benzersiz kayıt yönetimi | Ö3 |
| `tests/` | Birim ve entegrasyon testleri | Ortak |
| `docs/ANNOTATION_GUIDE.md` | Etiketleme protokolü | Ö1 / yürütücü |
| `docs/EXPERIMENT_PROTOCOL.md` | Dondurulmuş yöntem kararları (K1–K8), JSONL biçimi | Ortak |
| `docs/MORPHOLOGY_RUBRIC.md` | Morfoloji hakem rubriği | Ö1 / Ö3 |
| `docs/PROGRESS.md` | İlerleme, sorunlar ve kilometre taşları | Ortak |
| `app.py` | Gradio kullanıcı arayüzü | Ö3 |

### Veri ve sonuç klasörleri

| Klasör | İçerik |
|---|---|
| `data/raw/` | Kaynak görüntü ve metadata |
| `data/pilot/` | Ayrı pilot/geliştirme örnekleri |
| `data/images/` | Nihai değerlendirme görüntüleri |
| `data/annotations/` | Referans etiketler, kör tekrarlar, oracle geometri |
| `data/metadata/` | Manifest, veri ayrımları, lisans ve kaynak bilgileri |
| `results/predictions/` | Model yanıtları, JSONL (biçim: EXPERIMENT_PROTOCOL) |
| `results/geometry/` | Hough, oracle ve bozulmuş geometri; işaretli çıktılar |
| `results/metrics/` | Metrik ve istatistik tabloları; `judge/` altında morfoloji hakem dosyaları |
| `results/figures/` | Grafik ve hata analizi görselleri |
| `results/logs/` | Deney ayarları, süre, bellek ve hata kayıtları |

Boş dizinler Git tarafından izlenmez; gerekli olanlarda `.gitkeep` kullanılabilir. Bu ek dosyalar isteğe bağlıdır.

## 5. Teknolojiler ve kurulum

Python, PyTorch, Transformers, bitsandbytes, OpenCV, NumPy, SciPy, Pandas, Pillow, Gradio; etiketleme için Roboflow (referans) ve LabelMe (pilot). CUDA destekli NVIDIA GPU birincil çıkarım ortamıdır.

Hedef donanım RTX 4070 Laptop GPU (8 GB VRAM) ve 48 GB RAM'dir. 13B model için 4 bit nicemleme ve CPU offload pilotta denenir. Bellek ve süre uygun değilse T4 sınıfı GPU ortamları değerlendirilir. Modelin çalışabilirliği garanti değildir.

Depo ve bağımlılık dosyası oluşturulduktan sonra başlangıç ortamı:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch/CUDA ve LLaVA-LE bağımlılıklarının uyumlu sürümleri pilot aşamasında doğrulanıp sabitlenecektir. Model ağırlığı indirme komutları ve gerçek deney CLI seçenekleri uygulama tamamlandığında bu belgeye eklenecektir.

### Pilot ön işleme

Manifestteki pilot PNG'leri `data/pilot/` altına yerleştirdikten ve bağımlılıkları kurduktan sonra proje kökünde çalıştırın:

```bash
python -m src.vision.preprocessing
```

Komut yalnızca manifestte `pilot` olarak işaretlenen görüntüleri işler. Tek görüntü için `--image-id` kullanın. Çıktılar `results/dedektor_gelistirme/preprocessing/pilot/<image_id>/` altında ara PNG'ler ve `parameters.json` olarak saklanır. Ayarlar `configs/detector.yaml` dosyasındadır. Canny öncesi morfolojik kapanışı ayrı bir çıktı dizininde denemek için:

```bash
python -m src.vision.preprocessing --morphology-stage before_canny --out results/dedektor_gelistirme/preprocessing/pilot_before_canny
```

### Pilot Hough karşılaştırması

Manifestteki 10 pilot görüntü ve bunlarla aynı kimliği taşıyan LabelMe JSON dosyalarıyla çalıştırın:

```bash
python -m experiments.hough_pilot
```

Etiketlerin varsayılan konumu `data/annotations/labelme_pilot/`. Çıktılar `results/dedektor_gelistirme/hough_pilot/` altında profil bazında geometri JSON'u, görüntü metrikleri, `comparison.csv` ve piksel koordinatlı `error_cases.csv` olarak kaydedilir. Tek görüntüde sabit profili kullanmak için `src.vision.crater_detector.detect_image(image_id, image, config_path)` çağrılır.

### Pilot geometrik kanıt

Hough karşılaştırmasından sonra çalıştırın:

```bash
python -m src.vision.geometry_generator
```

`results/geometry/pilot/` altında oracle, Hough ve bozulmuş geometri JSON dosyaları ile kaynak ve görüntü bazında `marked.png` ve `geometry.txt` üretilir. `comparison.json` üç kaynağın oracle ile geometrik eşleşme metriklerini içerir. Bozulma ayarları `configs/detector.yaml` dosyasındaki `geometry_corruption` bölümünde kayıtlıdır.

### Çok ölçekli pilot girdileri ve K1

Pilot geometrileri hazır olduğunda çalıştırın:

```bash
python -m experiments.vision_pilot
```

`results/dedektor_gelistirme/vision_pilot/` altında koşul, geometri kaynağı ve görüntü kimliğine göre `image.png`, ilgili koşullarda `geometry.txt` ve B3 için `transforms.json` kaydedilir. B3 mozaiğinde solda ham görüntü, sağda yarıçapa göre en büyük üç adayın iki ölçekte işaretli kırpımları bulunur. Geometri metni tüm adayları içerir. Dönüşümler yarı açık piksel kenarı kutularını kullanır. Geometri merkezini mozaik dönüşümüne vermeden önce x ve y koordinatlarına 0,5 eklenir.

`k1.json` sayım, konum ve en büyük üç adayın boyut kayıtlarını içerir. `k1_metrics.csv` ve `k1_subgroups.csv` aynı pilot referansıyla hesaplanır. Entegrasyon için `experiments.conditions.build_condition_input` ve `build_k1_outputs` kullanılabilir.

Planlanan uygulama giriş noktaları (modüller geliştirildikten sonra):

```bash
python -m experiments.experiment_runner
python app.py
```

Bu komutlar şimdilik hedef kullanım biçimidir, çalıştığı test edilmiş komutlar değildir.

### VLM deneyine taşınan geometri profili

VLM deneylerinin ana geometri girdisi, görünen yay taramasını kullanan **`large_arc`** profilidir. [Ayar dosyası](configs/detector_large_pilot.yaml), [hazır pilot girdileri](results/large_pilot/inputs/) ve [150 test görüntüsü için aday kayıtları](results/final_detector/test/large_arc.json) kullanılabilir. İkinci büyük aday ekleyen `final` profili, sonraki karşılaştırmaların yeniden üretilebilmesi için [ayarlarıyla](configs/detector_final.yaml) ve [test kayıtlarıyla](results/final_detector/test/final.json) depoda tutulur.

### Görüntü işleme denemeleri ve seçim gerekçeleri

Pilot ayarları aynı 10 görüntüdeki 78 kesin referans kraterle geliştirildi. Eşleştirme bire bir yapıldı ve daire IoU ≥ 0,5 kullanıldı. Pilot tablosundaki doğru ve yanlış aday sayıları bu eşleştirmeye göredir.

| Deneme | Doğru / yanlış aday | Pilot mikro F1 | Bulgular ve sonraki karar |
| --- | ---: | ---: | --- |
| Özgün Hough `balanced` | 6 / 45 | 0,093 | 44 küçük referanstan yalnızca biri eşleşti. Algılama çözünürlüğü ve ön işleme yeniden denendi. [V2 raporu](results/dedektor_gelistirme/pilot_v2/README.md) |
| Hough V2, 3× algılama ve Canny öncesi kapanış | 12 / 33 | 0,195 | Tek yarıçap aralığı pilotta en iyi V2 sonucunu verdi. Kenar eşiğini gevşetmek doğru aday sayısını artırmadan sekiz yanlış aday ekledi. [V2 raporu](results/dedektor_gelistirme/pilot_v2/README.md) |
| Hough V3, geniş aday havuzu ve radyal Sobel filtresi | 14 / 35 | 0,220 | Daha düşük dairesellik eşiği ve radyal destek filtresi eşleşmeyi artırdı. Filtreler kapalıyken 127 adayın kapsadığı referans sayısı 16’da kaldı. Bu bulgu aday üretimini incelemeyi gerektirdi. [V3 raporu](results/dedektor_gelistirme/pilot_v3/README.md) |
| Hough V4, yarıçapa göre radyal destek | 15 / 21 | 0,263 | Yanlış aday sayısı düştü, sayım MAE’si V3’e göre 4,1’den 5,4’e yükseldi. Kaçırılan 63 kraterin 60’ı için ham havuzda IoU ≥ 0,5 aday bulunmadı. Üçü radyal filtrede elendi. Bu ölçüm, ek bir aday üreticisi denemeye gerekçe oluşturdu. [Aşama teşhisi](results/dedektor_gelistirme/ring_pilot/README.md) |
| Hough + halka taraması, sıkı | 27 / 39 | 0,375 | Özgün çözünürlükteki halka taraması V4’e göre 12 krater daha buldu. Geniş halka profili 33 doğru ve 56 yanlış aday verdi. Her iki profilde de yanlış adayları azaltmak için bir sonraki turda kontrast kontrolü denendi. [Halka taraması raporu](results/dedektor_gelistirme/ring_pilot/README.md) |
| İç/dış yönlü kontrast kontrolü | 26 / 8 | 0,464 | 1,5 oran eşiği 39 yanlış adayı sekize indirdi ve 27 doğru eşleşmenin 26’sını korudu. Daha sıkı 2,0 eşiği dört yanlış adayla birlikte doğru eşleşmeleri 22’ye düşürdü. Kalan 52 kaçırma nedeniyle kapsama odaklanan ek tarama denendi. [Kesinlik raporu](results/dedektor_gelistirme/precision_pilot/README.md) |
| Tüm yarıçap aralığında ek tarama | 36 / 27 | 0,511 | Mevcut adaylar korunarak 10 doğru eşleşme eklendi. Geniş sürüm 42 doğru ve 46 yanlış aday üretti. Seçilen dar sürüm dört büyük referansın tamamını kaçırdığı için büyük kraterlere yönelik geçiş denendi. [Duyarlılık raporu](results/dedektor_gelistirme/recall_pilot/README.md) |
| Görünen yay taraması, `large_arc` | 39 / 31 | 0,527 | Büyük halkalarda görünen yay üzerinden puanlama, sınırda kesilen iki referans dahil dört büyük kraterin üçünü buldu. Bu profil VLM deneyine taşındı. [Görünen yay raporu](results/large_pilot/README.md) |
| İkinci büyük aday, `final` | 40 / 32 | 0,533 | İlk büyük aday sınırda kesildiğinde, kuvvetli iç kontrastı olan ve tamamı görüntü içinde kalan ikinci bir adaya izin verildi. Pilotta dört büyük kraterin tamamı bulundu. Ayrılmış testte ek yanlış adayların sayısı ek doğru eşleşmeleri aştığı için bu sürüm VLM deneyinin ana profili olarak seçilmedi. [Son deneme raporu](results/final_detector/README.md) |

### Ayrılmış test ve son profilin seçilmeme gerekçesi

`large_arc` ve `final` ayarları, 150 ayrılmış test görüntüsü ve 2.664 Roboflow referans krateri üzerinde çalıştırılmadan önce sabitlendi. Pilot ve test mikro F1 skorları farklı görüntülerden hesaplandığı için profil değişikliğinin etkisi aşağıdaki aynı test kümesi karşılaştırmasıyla değerlendirilir.

| Profil | Doğru aday | Yanlış aday | Büyük krater (yarıçap >16 px) | Mikro F1 | Sayım MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`large_arc`, VLM için seçilen** | 407 | 611 | 58/725 | 0,2211 | 11,05 |
| `final`, karşılaştırma profili | 418 | 641 | 68/725 | 0,2246 | 10,78 |

`final`, 11 ek doğru eşleşme ve 30 ek yanlış aday üretti. Büyük krater eşleşmeleri 58’den 68’e, genel duyarlılık %15,3’ten %15,7’ye çıktı. Kesinlik %40,0’dan %39,5’e düştü. VLM’ye daha az yanlış konum ipucu vermek önceliklendirildiği için `large_arc` ile devam edildi. Bu seçim, dedektör düzeyinde ölçülen aday sayıları ve kesinliğe dayanır. Profillerin VLM yanıtları üzerindeki etkisi henüz ölçülmedi. [Ayrılmış test metrikleri](results/final_detector/test/comparison.csv)

## 6. Ortak veri sözleşmesi

Örnek geometri kaydı (temsili):

```json
{
  "image_id": "lunar_0001",
  "width": 1024,
  "height": 1024,
  "geometry_source": "hough",
  "crater_count": 1,
  "craters": [
    {"id": 1, "x": 0.25, "y": 0.42, "r": 0.08, "edge_confidence": null, "nearest_neighbor_distance_px": null}
  ]
}
```

Orijin sol üst köşedir; x sağa, y aşağı artar. `x = x_px / width`, `y = y_px / height`, `r = r_px / width`. Geometrik hesaplar piksel uzayında yapılır. Kaynak değerleri `oracle`, `hough`, `corrupted`; bilinmeyen ek alanlar `null` olur. Boş aday listesi geçerlidir.

Model yanıt biçimleri:

- Sayım: `{"sayi": 1}`.
- Konum ve boyut: `{"craters": [{"x": 0.25, "y": 0.42, "r": 0.08}]}`. Konum sorusu da yarıçap ister (K1).
- Morfoloji: `{"text": "..."}`.

JSONL satır biçiminin tamamı [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) dosyasındadır.

Deney kayıt anahtarı: `run_id + image_id + question_type`. Ham yanıt, ayrıştırılmış çıktı, durum, deneme numarası, model/prompt sürümü, konfigürasyon özeti ve süre saklanır. Ayrıştırma sırası JSON, regex, bir kez yeniden sorgulama şeklindedir. Ham yanıtlar üzerine yazılmaz.

## 7. Değerlendirme

Birincil metrikler sayım MAE, precision, recall, F1, eşleşen kraterlerin yarıçap bağıl hatası ve referansla eşleşmeyen tahmin oranıdır. Daire IoU ≥ 0,5 ve Macar algoritması birincil eşleştirme yaklaşımıdır; yumuşak eşleştirme ikincil analizdir. Yarıçap vermeyen konum yanıtları ikincil olarak merkez eşleşmesiyle değerlendirilir (K1). Boş durum ve ayrıştırma hatası kuralları K5'tedir.

Wilcoxon, McNemar, dokuz doğrulayıcı test için Holm düzeltmesi ve görüntü düzeyinde 1000 bootstrap örneklemesiyle %95 güven aralıkları planlanır. Morfolojik açıklamalar üç boyutlu 0–2 rubrikle ikincil olarak değerlendirilir ([docs/MORPHOLOGY_RUBRIC.md](docs/MORPHOLOGY_RUBRIC.md)). B2/B3/K2 kopyalama oranları ve K1/K2 kontrolleri, modelin geometriyi yalnızca aktarmasından öte katkı sağlayıp sağlamadığını incelemek içindir.

### Çalışan değerlendirme komutları

Aşağıdaki komutlar testlidir (`python -m pytest`). Model kayıtları ve geometri dosyaları gelince doğrudan çalışır.

```bash
# Geometrik metrikler, 9 doğrulayıcı test, alt gruplar -> results/metrics/
python -m src.evaluation.run_evaluation --records "results/predictions/*.jsonl"     --reference data/annotations/annotations.json     --geometry hough=results/geometry/hough.json corrupted=results/geometry/corrupted.json     --out results/metrics

# Grafikler ve sonuç tablosu -> results/figures/
python -m src.evaluation.report_figures --tables results/metrics --out results/figures

# Morfoloji: körleştirilmiş hakem istekleri, ardından puan özeti
python -m src.evaluation.rubric prepare --records "results/predictions/*.jsonl" --out results/metrics/judge
python -m src.evaluation.rubric summarize --judge results/metrics/judge/judge_responses.jsonl --out results/metrics
```

Girdi dosyalarının biçimi:

| Dosya | Üreten | Biçim |
|---|---|---|
| `results/predictions/*.jsonl` | Öğrenci 3 | Soru başına bir satır, [EXPERIMENT_PROTOCOL](docs/EXPERIMENT_PROTOCOL.md) |
| `results/geometry/{hough,corrupted}.json` | Öğrenci 2 | §6'daki geometri kaydı listesi, 150 görüntü, normalize koordinat |
| `data/annotations/annotations.json` | Öğrenci 1 | Referans ve oracle geometri (dondurulmuş, SHA-256 PROGRESS'te) |

## 8. Ekip ve Git çalışma düzeni

| Rol | Ana sorumluluk | Dal |
|---|---|---|
| Öğrenci 1 | Veri, metrikler, istatistik | `feature/dataset`, `feature/evaluation` |
| Öğrenci 2 | Görüntü işleme ve geometri | `feature/vision` |
| Öğrenci 3 | VLM, deney otomasyonu ve arayüz | `feature/vlm`, `feature/interface` |
| Ortak | Entegrasyon ve test | `develop`, `main` |

Öğrenci isimleri ve roller ekip tarafından kesinleştirilecektir. Resmî yürütücü, hangi teknik rolü üstlenirse üstlensin tek etiketleyici olarak kalır. Birleştirmeler pull request ve ekip incelemesi ile yapılır. Büyük görüntüler, ağırlıklar, API anahtarları, sanal ortam ve geçici sonuçlar Git'e yüklenmez. Veri ve model lisansları doğrulanmadan yeniden dağıtım yapılmaz.

## 9. İlk geliştirme adımları

- [x] Ortak GitHub deposu ve hedef klasör yapısını oluştur.
- [ ] LUCID erişimini ve LLaVA-LE ağırlıklarını doğrula.
- [x] 10 pilot görüntü seç, etiketleme protokolünü hazırla.
- [ ] Canny/Hough ile ilk adayları üret.
- [ ] Modeli yükle, ilk yanıtı al, bellek ve süreyi ölç.
- [ ] Ortak JSON şemasını ve modül arayüzlerini onayla.
- [ ] B0, B1 ve B2 pilot akışlarını uçtan uca çalıştır.
- [ ] Pilot sonuçları ve açık yöntem kararlarını danışmanla değerlendir.

Ayrıntılı görev kodları, 24 haftalık iç hedef ve 12 aylık resmî takvim için [PROJECT_PLAN.md](PROJECT_PLAN.md) dosyasına bakın.

## 10. Beklenen teknik çıktılar

150 görüntülük referans alt kümesi, üç geometri kaynağı, yedi koşulu kapsayan deney hattı, 8400 hedef model yanıtı, değerlendirme ve istatistik betikleri, grafikler, yeniden üretilebilir kurulum ve kullanıcının kendi görüntüsünü B0–B3 koşullarında inceleyebildiği Gradio prototipi.

## 11. Kaynaklar ve lisans

- LLaVA-LE / LUCID: https://arxiv.org/abs/2603.24696
- LLaVA-1.5: https://arxiv.org/abs/2310.03744
- Robbins krater kataloğu: https://doi.org/10.1029/2018JE005592

Bağlantılar araştırma önerisindeki kaynaklardır; bu README hazırlanırken erişim ve lisans koşulları yeniden doğrulanmamıştır. Depo lisansı ekip ve danışman tarafından belirlenecektir; henüz bir açık kaynak lisansı atanmış değildir.
