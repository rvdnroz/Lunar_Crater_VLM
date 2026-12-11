# Tüm boyutlarda krater duyarlılığı

Önceki kesinlik profili 78 referansın 26’sını buluyordu. Daha geniş halka taraması ile önceki çıktılar birlikte değerlendirildiğinde ham havuzda 64 referans için IoU ≥ 0,5 aday görüldü. Bu ölçüm yalnızca ham aday kapsamıdır.

Ek tarama 4–55 px yarıçap aralığında çalışır ve kesinlik profilinin adaylarını korur. Geniş havuzdaki her yeni aday kenar ve radyal destekten, mutlak iç yönlü kontrasttan ve iç/dış kontrast oranından geçer. Uygun adaylar halka skoru sırasıyla değerlendirilir ve mevcut adaylarla IoU üzerinden tekilleştirilir. Seçilen profil görüntü başına en fazla dört ek aday kabul eder. Geniş profil kontrast oranı eşiğini düşürür ve en fazla sekiz ek aday kabul eder.

| Profil | Tüm kraterler | Yarıçap 4–8 px | Yarıçap >8–16 px | Yarıçap >16 px | Yanlış aday | Mikro F1 | Sayım MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Önceki kesinlik profili | 26/78 | 17/44 | 9/30 | 0/4 | 8 | 0,464 | 4,8 |
| **Ek tarama** | **36/78** | **23/44** | **13/30** | **0/4** | **27** | **0,511** | **3,7** |
| Geniş ek tarama | 42/78 | 24/44 | 17/30 | 1/4 | 46 | 0,506 | 4,6 |

Seçilen profil duyarlılığı %33,3’ten %46,2’ye çıkardı. Kesinlik %76,5’ten %57,1’e düştü. Geniş profil %53,8 duyarlılık ve %47,7 kesinlik verdi. Seçilen profilde dört büyük referansın tamamı kaçtı. İkisi görüntü sınırında kesiliyor. Bu dört referans için ayrı doğrulama verisi bulunmadığından sonuç genellenemez.

Eşikler 10 pilot görüntüde seçildi ve aynı görüntülerde ölçüldü. Bağımsız test ve VLM yanıt ölçümü yapılmadı. [Profil karşılaştırması](hough/comparison.csv)

## Yeniden üretim

```powershell
$config = 'configs/detector_recall_pilot.yaml'
$out = 'results/dedektor_gelistirme/recall_pilot'
python -m experiments.hough_pilot --config $config --out "$out/hough"
python -m src.vision.geometry_generator --config $config --hough-pilot "$out/hough" --out "$out/geometry"
python -m experiments.vision_pilot --config $config --geometry "$out/geometry" --out "$out/inputs"
```

`inputs/` altında seçilen profil için 110 koşul girdisi ve 10 doğrudan K1 kaydı bulunur. İki profilin ayrı geometri kayıtları `hough/recall.json` ve `hough/recall_wide.json` dosyalarındadır.
