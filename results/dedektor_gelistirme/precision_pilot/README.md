# Yanlış adayları azaltma pilotu

Önceki Hough + halka profilinde 39 eşleşmeyen adayın 21’i Hough’tan, 18’i halka taramasından geldi. Üç aday kesin referanslarla IoU 0,2–0,5 aralığında örtüştü ve hiçbiri belirsiz krater etiketleriyle IoU ≥ 0,5 düzeyinde örtüşmedi. Değerlendirme 10 pilot görüntü, 78 kesin referans ve daire IoU ≥ 0,5 ile yapıldı.

Yeni kontrol, her adayın içinde ve dışında dairesel örnekler alır. Her bölgenin baskın yöndeki aydınlık–karanlık farkını karşılaştırır. İç farkın dış farka oranı yeterli olan adaylar tutulur. Oranın paydasına bir gri seviye eklenir. Kontrol, Hough ve halka adayları birleştirildikten sonra uygulanır. Görüntü dışına taşan örneklerde yansıtmalı sınır dolgusu kullanılır.

| Profil | Doğru aday | Yanlış aday | Küçük krater | Kesinlik | Mikro F1 | Sayım MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hough + halka, önceki | 27 | 39 | 18/44 | %40,9 | 0,375 | 4,0 |
| İç/dış oranı ≥ 1,0 | 27 | 16 | 18/44 | %62,8 | 0,446 | 4,3 |
| **İç/dış oranı ≥ 1,5** | **26** | **8** | **17/44** | **%76,5** | **0,464** | **4,8** |
| İç/dış oranı ≥ 2,0 | 22 | 4 | 16/44 | %84,6 | 0,423 | 5,6 |

Seçilen 1,5 eşiği, yanlış konum ipuçlarını azaltırken doğru adayları korumayı hedefler. Aday sayısını doğrudan krater sayısı olarak veren K1’de sayım hatası arttı. İçinde zayıf yönlü kontrast olan gerçek kraterler de elenebilir. Eşikler aynı 10 pilot görüntü üzerinde seçildi ve ölçüldü. Bağımsız test ve VLM yanıt ölçümü yapılmadı. [Ölçüm tablosu](hough/comparison.csv)

## Yeniden üretim

```powershell
$config = 'configs/detector_precision_pilot.yaml'
$out = 'results/dedektor_gelistirme/precision_pilot'
python -m experiments.hough_pilot --config $config --out "$out/hough"
python -m src.vision.geometry_generator --config $config --hough-pilot "$out/hough" --out "$out/geometry"
python -m experiments.vision_pilot --config $config --geometry "$out/geometry" --out "$out/inputs"
```
