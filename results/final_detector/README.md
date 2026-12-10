# Son krater dedektörü

Görünen yay taramasında ilk büyük aday görüntü sınırında kesiliyorsa, tarama ikinci bir büyük adaya izin verir. İkinci adayın çemberi bütünüyle görüntü içinde kalmalı, mevcut adaylarla yinelenmemeli ve 8 bit gri görüntüdeki iç yönlü kontrast genliği en az 60 olmalı. Önceden seçilen adaylar korunur.

## Pilot

10 pilot görüntüde 78 kesin krater, daire IoU ≥ 0,5 ve bire bir eşleştirme kullanıldı.

| Profil | Doğru aday | Yanlış aday | Büyük krater (yarıçap >16 px) | Mikro F1 |
| --- | ---: | ---: | ---: | ---: |
| Önceki görünen yay taraması | 39 | 31 | 3/4 | 0,527 |
| Son profil | 40 | 32 | 4/4 | 0,533 |

Pilot sonuçları ayar seçiminde kullanılan görüntülere aittir. Büyük krater alt grubunda dört referans vardır. [Pilot profilleri](pilot/hough/comparison.csv)

## Ayrılmış test

Test karşılaştırması manifestteki 150 görüntü ve 2.664 Roboflow referans krateriyle yapıldı. İki profil test çalıştırılmadan önce sabitlendi.

| Profil | Doğru aday | Yanlış aday | Büyük krater (yarıçap >16 px) | Mikro F1 | Sayım MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Önceki görünen yay taraması | 407 | 611 | 58/725 | 0,2211 | 11,05 |
| Son profil | 418 | 641 | 68/725 | 0,2246 | 10,78 |

Son profil 11 ek doğru eşleşme ve 30 ek yanlış aday üretti. Ek doğru eşleşmelerin 10’u büyük krater grubunda. Test duyarlılığı %15,3’ten %15,7’ye çıkarken kesinlik %40,0’dan %39,5’e düştü. Sonuçlar doğrudan dedektör çıktısına aittir. Depodaki VLM çıkarım modülleri boş olduğundan VLM yanıtı ölçülmedi. [Test profilleri](test/comparison.csv)

## Yeniden üretim

```powershell
$config = 'configs/detector_final.yaml'
$pilot = 'results/final_detector/pilot'
python -m experiments.hough_pilot --config $config --out "$pilot/hough"
python -m src.vision.geometry_generator --config $config --hough-pilot "$pilot/hough" --out "$pilot/geometry"
python -m experiments.vision_pilot --config $config --geometry "$pilot/geometry" --out "$pilot/inputs"
python -m experiments.detector_test --config $config --profile large_arc --profile final --workers 4
```

`pilot/inputs/` altında 110 VLM girdisi ve 10 K1 kaydı yer alır. `test/final.json` son profilin 150 test görüntüsü için ortak şemadaki aday kayıtlarını içerir.
