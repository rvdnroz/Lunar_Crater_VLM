# Etiketleme Protokolü (D08)

**Sürüm:** 0.4
**Sorumlu:** Öğrenci 1 / proje yürütücüsü
**Etiketleyici:** Yalnızca proje yürütücüsü. Etiketleme ekip içinde bölünmez.

Bu belge 150 nihai değerlendirme görüntüsü ve 10 pilot görüntü için krater merkezlerinin ve yarıçaplarının nasıl etiketleneceğini tanımlar. Pilot (D09) sonrasında kurallar gözden geçirilir. Nihai etiketleme başladıktan sonra protokol yalnızca sürüm numarası artırılarak ve değişiklik kaydı yazılarak değiştirilebilir.

## 1. Araç ve dışa aktarım

### 1.1 Birincil referans (v0.4): Roboflow arayüzünde elle kutu etiketleme

Pilotta LabelMe'de çokgenle etiketlemenin 150 görüntü için çok uzun sürdüğü görüldü. Birincil referans bu nedenle şu yöntemle üretildi:

1. 150 test görüntüsü Roboflow'a yüklendi.
2. Yürütücü her krateri Roboflow'un kutu aracıyla **elle** çizdi. Auto Label ya da otomatik öneri kullanılmadı.
3. Etiketler YOLO formatında, ön işleme ve veri artırma uygulanmadan dışa aktarıldı (`data/annotations/roboflow/`).
4. Kutular `src.dataset.import_yolo` ile daireye çevrildi:
   - Merkez kutunun merkezidir, r = (w + h) / 4.
   - Görüntü kenarına değen kutularda çap uzun kenardır ve merkez kırpılan kenardan içeri kaydırılır.
   - Merkezi görüntü dışına düşen kutular, `boulder` sınıfı ve çapı 8 px'ten küçük kutular alınmaz.

```bash
python -m src.dataset.import_yolo data/annotations/roboflow --images data/images --out data/annotations/annotations.json
```

Raporda yöntem şöyle tanımlanır: "Kraterler yürütücü tarafından Roboflow arayüzünde sınırlayıcı kutularla elle etiketlendi ve kutular daireye çevrildi."

### 1.2 Pilot ve kör tekrar: elle etiketleme

| Araç | Şekil | Dışa aktarım | Dönüştürücü |
|---|---|---|---|
| LabelMe (önerilen) | `circle`: önce merkeze, sonra kenara tıkla | Görüntü başına `.json` | `from_labelme` |
| CVAT | `ellipse` (rx ≈ ry) | "CVAT for images 1.1" XML | `from_cvat_xml` |

- Etiket adı her zaman `crater` olmalıdır. Diğer etiketler dönüştürmede yok sayılır.
- CVAT'te elips eksenleri arasındaki fark %10'u geçerse dönüştürücü hata verir. Bu durumda etiket daireye düzeltilir.
- Ortak JSON'a aktarım:

```bash
python -m src.dataset.annotation_utils --labelme-dir data/annotations/labelme_primary --out data/annotations/annotations.json --annotator-session primary
python -m src.dataset.annotation_utils --labelme-dir data/annotations/labelme_repeat --out data/annotations/annotations_blind_repeat.json --annotator-session blind_repeat
```

Dönüştürücü her kaydı ortak şemaya göre doğrular (`crater_count`, 0–1 aralığı, pozitif yarıçap, benzersiz `id` ve `image_id`).

## 2. Görüntü hazırlığı

- Görüntüler orijinal çözünürlükte açılır. Yeniden boyutlandırma, kırpma ve döndürme yapılmaz.
- Kontrast ve parlaklık yalnızca araç içindeki görüntüleme ayarıyla değiştirilebilir; dosya değiştirilmez.
- Görüntüleme yakınlaştırması serbesttir. Küçük kraterler için en az %200 yakınlaştırma önerilir.
- Hough adayları, LLaVA çıktıları ve Robbins kataloğu etiketleme sırasında **açılmaz**. Referans etiketler test edilen yöntemlerden bağımsız olmalıdır. Kör tekrarda otomatik öneri de kullanılmaz (bkz. §6).

## 3. Krater tanımı ve daire yerleştirme

1. Krater, dairesel ya da dairesele yakın bir çöküntüdür. Belirtileri: kenar sırtı (rim), aydınlatma yönüne bağlı gölge/parlak hilal çifti ve iç taban.
2. Daire **kenar sırtının tepe çizgisine** oturtulur. Dış ejekta örtüsü ve dış gölge daireye dahil edilmez.
3. Merkez, kenar sırtına en iyi uyan dairenin merkezidir. Gölgenin merkezi kullanılmaz.
4. Hafif eliptik kraterlerde iki eksenin ortalamasına yakın bir daire seçilir.
5. Kenarın yalnızca bir yayı görünüyorsa ve bu yay çevrenin yarısından azını kapsıyorsa krater etiketlenmez.

## 4. Özel durumlar

| Durum | Kural |
|---|---|
| **Küçük kraterler** | Çapı **≥ 8 piksel** olan kraterler etiketlenir. Daha küçük olanlar etiketlenmez. (Eşik pilotta, Hough'un en küçük yarıçap ayarıyla birlikte kesinleştirilecek.) |
| **Silik / aşınmış kraterler** | Kenar çevrenin en az yarısında seçilebiliyorsa etiketlenir. Emin olunamayanlar `crater_uncertain` etiketiyle işaretlenir. Bu etiket birincil referansa alınmaz ve ayrıca sayılır. |
| **Örtüşen kraterler** | Her krater kendi kenarına göre ayrı daire olarak etiketlenir. Daireler örtüşebilir. Genç krater yaşlı kraterin kenarını kesiyorsa yaşlı kraterin görünür yayına göre daire tamamlanır. |
| **İç içe kraterler** | İç taban üzerindeki küçük krater ayrı etiketlenir. |
| **Görüntü kenarı** | **Merkezi görüntü içinde** olan ve kenarının en az yarısı görünen krater etiketlenir. Daire görüntü sınırını aşabilir. Merkezi dışarıda kalan krater etiketlenmez (şema merkezin 0–1 aralığında olmasını zorunlu tutar). |
| **Zincir / ikincil krater kümeleri** | Ayrı ayrı seçilebilen her çukur ayrı etiketlenir. Seçilemeyen küme etiketlenmez ve görüntü notuna yazılır. |
| **Gölgede tamamen kaybolan kenar** | Görünür yay kuralı (≥ yarım çevre) uygulanır. Uygulanamıyorsa etiketlenmez. |
| **Kraterin olmadığı görüntü** | Boş etiket dosyası kaydedilir. Boş liste geçerli bir referanstır. |

## 5. Oturum düzeni ve kayıt

- Her oturumun başında ve sonunda saat kaydedilir. Görüntü başına süre ve krater sayısı `data/annotations/annotation_log.csv` dosyasına yazılır (D09 iş yükü ölçümü). Sütunlar: `image_id, session, start, end, n_craters, n_uncertain, notes`.
- Tek oturum en fazla 90 dakika sürer. Yorgunluk hatalarını azaltmak için aralarda mola verilir.
- Görüntüler `image_id` sırasıyla değil, `sampling.py` ile üretilen karışık sırayla etiketlenir.

## 6. Kör tekrar etiketleme (D11, D12)

1. `select_blind_repeat(test_ids, n=30, seed=2209)` ile en az 30 görüntü seçilir. Seçim listesi `data/metadata/blind_repeat_ids.txt` dosyasına yazılır.
2. Tekrar, ilk etiketlemeden **ayrı bir oturumda** yapılır. (v0.1'deki 7 günlük bekleme v0.3'te kaldırıldı. Kısa aralık bellek etkisiyle tutarlılığı artırabilir; bu durum raporda sınırlılık olarak belirtilir.)
3. İlk etiketler tekrar sırasında açılmaz. Tekrar elle ve otomatik öneri kullanılmadan yapılır: ayrı bir Roboflow projesinde ya da LabelMe ile. Tekrar etiketleri ayrı klasöre (`labelme_repeat` ya da `roboflow_repeat`) kaydedilir.
4. Tutarlılık `annotation_agreement` ile ölçülür: IoU ≥ 0,5 ile bire bir eşleşme, oran = 2·eşleşen / (n₁ + n₂). Havuzlanmış oran `pooled_agreement` ile hesaplanır. **Hedef ≥ 0,80.**
5. Hedefin altında kalınırsa uyuşmazlıklar türüne göre (küçük, silik, örtüşen, kenar) sınıflandırılır. İlgili kural netleştirilir, protokol sürümü artırılır ve etkilenen görüntüler yeni kurala göre düzeltilir. Ham ilk ve tekrar etiketleri silinmez.
6. Birincil referans her zaman **ilk** etiketlemedir (protokol düzeltmeleri hariç). Tekrar etiketleri yalnızca tutarlılık ölçümü için kullanılır.

## 7. Robbins kataloğuyla çapraz kontrol (D13)

- Yalnızca coğrafi koordinatı ve ölçeği bilinen görüntülerde, etiketleme **bittikten sonra** yapılır.
- Katalog yardımcı kaynaktır. Manuel etiketler esas alınır ve katalog farkı nedeniyle etiket değiştirilmez. Farklar not edilir.
- **Sonuç (2026-12-02):** Uygulanamadı. LUCID görüntülerinin projeksiyonu ve parça konumları belgelenmemiş; ayrıntılar `docs/PROGRESS.md` (D13).

## 8. Çıktılar ve sürümleme

| Dosya | İçerik |
|---|---|
| `data/annotations/annotations.json` | Birincil referans etiketleri (`annotator_session = roboflow`) |
| `data/annotations/annotations_blind_repeat.json` | Kör tekrar etiketleri |
| `data/annotations/oracle_geometry.json` | Referanstan üretilen oracle geometri (`geometry_source = oracle`) |
| `data/annotations/annotation_log.csv` | Süre ve yoğunluk kaydı |
| `data/metadata/agreement_report.csv` | Görüntü düzeyi tekrar tutarlılığı |

Her dosya `schema_version` alanı taşır. Nihai deneylerden önce etiketler dondurulur (P08). Dondurulan sürümün commit'i ve dosya özetleri (SHA-256) `docs/PROGRESS.md` dosyasına yazılır.

## 9. Değişiklik kaydı

| Sürüm | Tarih | Değişiklik |
|---|---|---|
| 0.1 | 2026-12-01 | İlk taslak. Küçük krater eşiği ve silik krater kuralı pilotta doğrulanacak. |
| 0.2 | 2026-12-02 | Pilot: 10 görüntü LabelMe ile elle etiketlendi. Çokgenler daireye uyduruldu; kenara yaslanan çokgenlerde uydurmanın bozulduğu görüldü. Elle etiketleme 150 görüntü için çok uzun bulundu. Birincil referans Roboflow'da üretildi (§1.1). Kör tekrar elle yapılacak. 8 px eşiği korundu. |
| 0.3 | 2026-12-02 | Kör tekrar için 7 günlük bekleme kaldırıldı; ayrı oturum yeterli (D11'in plandaki tanımı). |
| 0.4 | 2026-12-03 | §1.1 düzeltildi: birincil referans kutuları Roboflow'da elle çizildi; Auto Label kullanılmadı (önceki sürümlerdeki "Auto Label + inceleme" ifadesi yanlıştı). |
