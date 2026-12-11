# Yeni görüntülerde Hough filtre karşılaştırması

Önceki V3 pilot deneyindeki altı profil aynı ayarlarla çalıştırıldı. Ön işleme CLAHE, Gauss filtresi, morfolojik kapanış ve Canny adımlarını kullanıyor. Hough araması 3× büyütülmüş görüntüde çalışıyor. Profiller aday havuzunun genişliği, kenar desteği ve radyal gradyan desteği eşiklerinde ayrışıyor.

## Sonuçlar

Toplam 4.007 görüntü işlendi. Aşağıdaki mikro F1 değerleri yüzde olarak verilmiştir.

| Profil | LUCID pilot (10) | LUCID özgün test (150) | Elle etiketli dış set (767) | Robbins (3.000) |
|---|---:|---:|---:|---:|
| `v2` | 19,51 | 5,26 | 15,61 | 9,87 |
| `v2_radial` | 21,62 | 5,22 | 15,76 | 9,09 |
| `broad_edges_only` | 18,63 | 6,27 | 14,40 | 11,08 |
| `unfiltered` | 15,61 | **8,19** | 15,21 | **12,37** |
| `pilot_v3` | **22,05** | 6,32 | 16,29 | 10,40 |
| `broader_radial` | 21,90 | 8,01 | **17,20** | 11,34 |

- Elle etiketli dış sette `broader_radial`, filtresiz profile göre eşleşmeyen adayları 9.674’ten 4.246’ya, doğru eşleşmeleri 1.826’dan 1.576’ya düşürdü. Kesinlik %15,88’den %27,07’ye yükseldi. Duyarlılık %14,60’tan %12,60’a indi.
- Robbins’te aynı filtre eşleşmeyen adayları 37.677’den 15.313’e, doğru eşleşmeleri 10.472’den 8.208’e düşürdü. Kesinlik %21,75’ten %34,90’a yükseldi. Duyarlılık %8,64’ten %6,77’ye indi. Filtresiz profil Robbins’in üç bölümünde de en yüksek mikro F1’i aldı.
- Özgün LUCID testinde `broader_radial` ile mikro F1 %8,19’dan %8,01’e ve eşleşmeyen aday sayısı 1.811’den 666’ya indi. On görüntülük pilotta öne çıkan `pilot_v3`, üç büyük etiketli kümede de `broader_radial` profilinin gerisinde kaldı.
- 80 yeni LUCID görüntüsünde filtresiz profil 979 aday, `broader_radial` 381 aday üretti. Görüntü başına ortalama aday sayısı 12,24’ten 4,76’ya indi. Sıfır adaylı görüntü sayısı 2’den 7’ye çıktı.

## Veri ve ölçüm

- Eski LUCID pilotundaki 10 görüntü ile özgün testteki 150 görüntü kendi referans etiketleriyle ölçüldü. Pilot referanslarında onaylı ve çapı en az 8 px olan kraterler kullanıldı. Kör tekrar görüntüleri özgün testin tekrar etiketleme örnekleri olduğu için değerlendirmeye ikinci kez eklenmedi.
- Dış kaynaklı 767 elle etiketli LRO ve 3.000 Robbins görüntüsü kaynaklarına ve özgün bölümlerine göre ölçüldü. YOLO kutuları depodaki mevcut kutudan daireye dönüştürme işleviyle çevrildi. Dış JPEG'ler, piksel tabanlı eşikleri eski LUCID deneyindeki gibi uygulamak için alan enterpolasyonuyla 224 × 224 boyutuna getirildi. Katalog kapsamı, görüntü ölçeği ve işaretleme kuralları veri kaynaklarına göre değişiyor.
- Elle etiketli kümede `lro_val_719.jpg` dosyasındaki sınırdan kesilmiş bir kutu, daire merkezi görüntü dışında kaldığı için dönüşüm sırasında elendi. Bu kümede ölçüm 12.506 referans daireyle yapıldı.
- Yeni 80 LUCID görüntüsünde aday sayısı ve konumları kaydedildi. Bu görüntüler için referans etiketleri olmadan F1 ve sayım hatası hesaplanmadı.
- Etiketli görüntülerde daire IoU ≥ 0,50 ve bire bir Macar eşleştirmesi kullanıldı. Mikro skorlar her kaynak içinde TP, FP ve FN toplamlarından üretildi. CSV'deki `circles_px` sütunu işlenen görüntü üzerindeki `[x, y, yarıçap]` değerlerini içeriyor. Sayım MAE, görüntü başına mutlak adet farkının ortalaması.

[Kaynak bazında sonuçlar](comparison.csv) · [Bölüm bazında sonuçlar](by_split.csv)

## Yeniden üretim

```powershell
.\.venv\Scripts\python.exe -m experiments.external_filter_comparison --workers 12
```
