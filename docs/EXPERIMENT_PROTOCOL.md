# Deney Protokolü: Dondurulmuş Kararlar

**Sürüm:** 1.0 · **Dondurulma tarihi:** 2026-12-02 · **Sorumlu:** Öğrenci 1

Bu belgedeki kararlar **model sonuçları görülmeden önce** alınmıştır (P08). Sonuçlar görüldükten sonra değiştirilmez. Değişiklik gerekirse sürüm numarası artırılır, gerekçe yazılır ve değişiklik raporda "plandan sapma" olarak belirtilir.

## Kararlar

| # | Konu | Karar | Kodda karşılığı | Etkilenen |
|---|---|---|---|---|
| K1 | **P01:** Konum sorusu | Konum sorusu her krater için `x, y, r` ister (normalize). Tüm koşullarda aynı soru sorulur. **Birincil ölçüt:** daire IoU ≥ 0,5, Macar eşleştirmesi (önce ata, sonra ele). Yarıçap vermeyen yanıtlar silinmez; merkez eşleşmesiyle (uzaklık ≤ r_ref) **ikincil** olarak değerlendirilir. | `evaluate_image(method=None)`: (N,3) → `iou`, (N,2) → `center` | Öğrenci 3 (prompt şablonu, M07) |
| K2 | Boyut sorusu | Referans, görüntüdeki **en büyük 3 krater**dir (3'ten az varsa hepsi). Metrikler: eşleşen kraterlerde yarıçap bağıl hatası, F1 (IoU ≥ 0,5). | `SIZE_REF_TOP_K = 3` | Öğrenci 1 |
| K3 | **P02:** B1 tanımı | **B1 = yalnızca görsel işaret** (adaylar görüntüye çizilir, metinde koordinat yok). B2 = yalnızca metinsel geometri, B3 = görsel işaret + metin. Önerinin §2.6 bölümündeki B1 metin ifadesi bu tanımla geçersiz sayılır. | Koşul adları JSONL'deki `condition` alanından okunur | Öğrenci 2 ve 3 |
| K4 | **P07:** Alt gruplar (D28) | **Küçük krater:** çap 8–16 px (≈1–2 km). **Örtüşen krater:** başka bir referans daireyle kesişen (merkez uzaklığı < r₁ + r₂). Alt gruplar keşfedicidir; konum sorusunda alt grup recall'u raporlanır. | `SMALL_DIAMETER_PX = (8, 16)`, `crater_subgroups` | Öğrenci 1 |
| K5 | **P06:** Boş durumlar ve ayrıştırma | Referans da tahmin de boşsa P = R = F1 = 1. Tahmin boşsa precision ve halüsinasyon oranı tanımsızdır (NaN); ikili halüsinasyon göstergesi 0'dır. Ayrıştırılamayan ya da şemaya uymayan yanıt: **birincil analizde "sıfır krater"**, ikincil analizde dışlanır. Aynı soru yeniden sorulduysa en yüksek `attempt` kullanılır. | `EMPTY_POLICY`, `parse_failure_policy`, `read_jsonl` | Öğrenci 1, Öğrenci 3 (`parse_status`, `attempt`) |
| K6 | D13: Robbins kataloğu | Bir kez denenir. LUCID görüntülerinin coğrafi konumu kataloğa güvenilir biçimde oturtulamazsa adım gerekçesiyle "uygulanamadı" olarak kaydedilir. | — | Öğrenci 1 |
| K7 | Referans etiket yöntemi | 150 test görüntüsünde Roboflow Auto Label (`ilyas-b/moon-craters-dataset` modeli) önerileri yürütücü tarafından görüntü görüntü incelenip onaylandı. Kör tekrar (30 görüntü) Auto Label olmadan, elle yapılır. Ayrıntılar: `docs/ANNOTATION_GUIDE.md` §1.1. | `src/dataset/import_yolo.py` | Tüm ekip (raporlama) |
| K8 | Ayar ve test ayrımı (P03) | Hough parametreleri, prompt şablonları ve bozulma ayarları **test görüntüleri ve test etiketleri kullanılmadan** belirlenir. Ayar için pilot görüntüleri ya da test seti dışındaki LUCID görüntüleri kullanılır. | — | Öğrenci 2 ve 3 |

## Doğrulayıcı testler (değişmedi)

| Test | Karşılaştırma | Metrik (soru) | Test |
|---|---|---|---|
| H1a / H1c | B2-hough, B3-hough – B0 | Sayım mutlak hatası (sayım sorusu) | Wilcoxon |
| H1b / H1d | B2-hough, B3-hough – B0 | Görüntü F1 (konum sorusu) | Wilcoxon |
| H2a / H2b | B2-hough, B3-hough – B0 | İkili halüsinasyon (konum sorusu) | Kesin McNemar |
| H3a–c | B3 oracle / hough / corrupted ikili | Sayım mutlak hatası | Wilcoxon |

Holm düzeltmesi (α = 0,05), görüntü düzeyinde 1.000 bootstrap ile %95 GA, `seed = 2209`.

## Model kayıtları için beklenen JSONL biçimi (Öğrenci 3)

Her satır bir soru:

```json
{"run_id": "B3-hough-v1", "image_id": "N01.500_W10.000_r01_c07", "question_type": "location",
 "condition": "B3", "geometry_source": "hough", "parsed_response": {"craters": [{"x": 0.25, "y": 0.42, "r": 0.08}]},
 "parse_status": "ok", "attempt": 1, "raw_response": "...", "model_version": "...", "prompt_version": "..."}
```

- `question_type`: `count`, `location`, `size`, `morphology` (Türkçe karşılıkları `sayim`, `konum`, `boyut`, `morfoloji` da kabul edilir).
- `condition`: `B0`, `B1`, `B2`, `B3`, `B3-T`, `K2`. `geometry_source`: `oracle`, `hough`, `corrupted` ya da B0 için `null`.
- `parse_status`: başarılıysa `ok`, değilse başka herhangi bir değer.
- Sayım yanıtı: `{"sayi": 12}`. Konum ve boyut yanıtı: `{"craters": [{"x", "y", "r"}]}`, normalize (`x = x_px/width`, `y = y_px/height`, `r = r_px/width`).

Değerlendirme komutu:

```bash
python -m src.evaluation.run_evaluation --records "results/raw/*.jsonl" \
    --reference data/annotations/annotations.json \
    --geometry hough=data/geometry/hough.json corrupted=data/geometry/corrupted.json \
    --out results/tables
```
