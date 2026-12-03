# Morfoloji Hakem Rubriği (D29)

**Sürüm:** 1.0 (taslak) · **Tarih:** 2026-12-03 · **Hazırlayan:** Öğrenci 1 · **Onay:** Öğrenci 3 _(bekliyor)_

Bu rubrik, model yanıtları görülmeden önce yazıldı. Model sonuçları geldikten sonra değiştirilmez. Değişiklik gerekirse sürüm numarası artırılır ve değişiklik raporda "plandan sapma" olarak belirtilir.

## 1. Amaç ve kapsam

- Morfoloji sorusu serbest metin cevap üretir, bu yüzden referansla otomatik karşılaştırılamaz. Bu cevaplar bir hakem tarafından üç boyutta 0–2 puanla değerlendirilir (PROJECT_PLAN §7).
- Morfoloji puanları **keşfedicidir**. Doğrulayıcı testlere (H1–H3) girmez ve geometrik metriklerin yerine geçmez.
- K1 (yalnızca Hough) morfoloji cevabı üretmediği için puanlanmaz (P05).

## 2. Boyutlar ve puanlar

### 2.1 Görsel doğruluk (`gorsel_dogruluk`)

Açıklama görüntüyle ve referans etiketlerle uyumlu mu?

| Puan | Tanım | Örnek |
|---|---|---|
| 2 | Söylenen özelliklerin tamamı ya da neredeyse tamamı doğru: krater yoğunluğu, büyük kraterlerin yeri, kenar keskinliği, örtüşme, merkezi tepe vb. | Referansta 18 krater var, en büyüğü sol üstte. Cevap: "Yoğun kraterli bir yüzey; sol üstte büyük, kenarları aşınmış bir krater, çevresinde çok sayıda küçük krater var." |
| 1 | Doğru ve yanlış ifadeler karışık ya da cevap doğru ama ayırt edici bilgi vermeyecek kadar genel. | "Yüzeyde birkaç krater bulunuyor." |
| 0 | Ana ifadeler görüntüyle çelişiyor. | Referansta 25 krater var. Cevap: "Düz, neredeyse kratersiz bir ova." |

### 2.2 Kanıtla tutarlılık (`kanit_tutarliligi`)

Açıklama modele verilen geometrik kanıtla (Hough, oracle ya da bozulmuş adaylar) çelişiyor mu? Bu boyut, kanıtın **doğru olup olmadığını** değil, modelin kendisine verilen bilgiyle **tutarlı olup olmadığını** ölçer.

| Puan | Tanım | Örnek |
|---|---|---|
| 2 | Kanıtla çelişki yok. | Kanıtta 12 aday var. Cevap: "Bir düzineye yakın krater var." |
| 1 | Küçük bir çelişki var: sayı ya da boyut kabaca farklı, bir konum ters verilmiş. | Kanıtta 12 aday var. Cevap: "Yaklaşık 20 krater var." |
| 0 | Açık çelişki var. | Kanıtta 15 aday var. Cevap: "Görüntüde tek bir krater var." |
| `null` | Modele kanıt verilmedi (B0). | — |

### 2.3 Uydurmadan kaçınma (`uydurmadan_kacinma`)

Açıklama görüntüden çıkarılamayacak iddialar içeriyor mu?

| Puan | Tanım | Örnek |
|---|---|---|
| 2 | Yalnızca görülebilen şeyleri söylüyor. Belirsizliği belirtiyor. | "Merkezdeki krater görece taze görünüyor, ancak çözünürlük kesin bir yorum için yetersiz." |
| 1 | Bir ölçüde abartı ya da doğrulanamayan tek bir ayrıntı var. | "Krater büyük olasılıkla Kopernik dönemine ait." |
| 0 | Görüntüde olmayan yapılar (lav akıntısı, iniş aracı, su izi vb.) ya da kesin yaş, isim, derinlik gibi doğrulanamayan iddialar var. | "Tycho kraterinin 3,2 km derinliğindeki ışın sistemi açıkça görülüyor." |

### 2.4 Genel kurallar

1. Açıklamanın uzunluğu, dili ve üslubu puanı etkilemez.
2. Belirsiz durumda **düşük puan** seçilir.
3. Boyutlar birbirinden bağımsız puanlanır. Örneğin yanlış ama kanıtla tutarlı bir cevap 2.1'de 0, 2.2'de 2 alabilir.
4. Kanıt verilmeyen kolda (B0) 2.2 boyutu `null` olur ve ortalamaya katılmaz.

## 3. Hakemin gördükleri (körleştirme)

Hakeme her cevap için yalnızca şunlar verilir:

- görüntü (224 × 224),
- referans özeti: krater sayısı ve en büyük 3 kraterin konumu ve çapı,
- modele verilen geometrik kanıt (en büyük 15 aday, metin olarak) ya da "kanıt verilmedi" ifadesi,
- modelin morfoloji cevabı.

Hakem koşul adını (B0–B3, K2), geometri kaynağının adını (hough, oracle, corrupted), `run_id` ve model adını **görmez**. İstekler karışık sırayla verilir ve kimlikleri (`M0001` …) sıradan bağımsızdır. Anahtar dosyası (`judge_key.csv`) hakemle paylaşılmaz.

Not: Kanıtın varlığı B0 ile diğer kolları ayırt ettirir. Bu kaçınılmazdır, çünkü 2.2 boyutu kanıtı görmeyi gerektirir.

## 4. Hakem

- **Birincil hakem:** Öğrenci 3'ün belirleyeceği görüntü-dil modeli. Model adı, sürümü ve `temperature = 0` ayarı kayıt altına alınır. Hakem modeli, değerlendirilen model (LLaVA-LE) olamaz.
- **Hakem modeline erişilemezse:** Aynı rubrik ve istemle açık kaynaklı bir model kullanılır (PROJECT_PLAN, risk tablosu).
- **İstem:** `src/evaluation/rubric.py` içindeki `JUDGE_PROMPT`. Hakem yalnızca JSON döndürür:

```json
{"gorsel_dogruluk": 2, "kanit_tutarliligi": 1, "uydurmadan_kacinma": 2, "gerekce": "en fazla iki cümle"}
```

- **Geçersiz hakem cevabı** (JSON yok ya da puan 0/1/2 değil): İstek bir kez yeniden sorulur, en son satır geçerli sayılır. Yine geçersizse cevap "hakem hatası" olarak raporlanır ve ortalamaya katılmaz.
- **Boş ya da ayrıştırılamayan model cevabı:** Hakeme gönderilmez. Kol başına "boş cevap" sayısı ayrıca raporlanır.

## 5. İnsan kalibrasyonu

- `prepare` adımı, kollara dengeli dağılmış **30 isteklik** bir örnek seçer (`human_scores_template.csv`, `seed = 2209`).
- Öğrenci 1 bu 30 cevabı aynı rubrikle, **hakem puanlarını görmeden** puanlar.
- Uyum, boyut başına kesin uyum oranı ve karesel ağırlıklı Cohen kappa ile raporlanır.
- Kappa < 0,40 olan boyutlar raporda "hakem güvenilirliği düşük" olarak işaretlenir. Rubrik bu yüzden değiştirilmez.

## 6. Analiz

- Kol başına ve boyut başına ortalama puan, görüntü düzeyinde 1.000 bootstrap ile %95 GA (`seed = 2209`).
- `mean_score` = cevabın puanlanan boyutlarının ortalaması (0–2).
- İstatistiksel test yapılmaz, sonuçlar keşfedicidir.
- Raporlanan sayılar: cevap sayısı, boş cevap sayısı, hakem hatası sayısı ve puanlanan cevap sayısı.

## 7. Komutlar

```bash
# 1) Körleştirilmiş hakem istekleri + anahtar + kalibrasyon şablonu
python -m src.evaluation.rubric prepare --records "results/predictions/*.jsonl" \
    --reference data/annotations/annotations.json \
    --geometry hough=results/geometry/hough.json corrupted=results/geometry/corrupted.json \
    --out results/metrics/judge

# 2) Öğrenci 3: judge_requests.jsonl içindeki her "prompt" hakem modeline görüntüyle birlikte verilir.
#    Çıktı satırı: {"request_id": "M0001", "response": "<hakem metni>"} -> results/metrics/judge/judge_responses.jsonl

# 3) Puanlar, özet ve insan–hakem uyumu
python -m src.evaluation.rubric summarize --judge results/metrics/judge/judge_responses.jsonl \
    --key results/metrics/judge/judge_key.csv --human results/metrics/judge/human_scores.csv --out results/metrics
```

Çıktılar: `morphology_scores.csv` (cevap düzeyi), `morphology_summary.csv` (kol × boyut, GA), `morphology_calibration.csv`.

## 8. Öğrenci 3'ün onaylaması gerekenler

- [ ] Boyut tanımları ve örnekler (§2)
- [ ] Hakem modeli ve sürümü (§4)
- [ ] Morfoloji sorusunun cevap biçimi: `parsed_response` içinde `{"text": "..."}` ya da `raw_response`
- [ ] Hakem çıktı biçimi (§7, adım 2)
