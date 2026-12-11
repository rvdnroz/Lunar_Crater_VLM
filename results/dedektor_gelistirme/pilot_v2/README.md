# Öğrenci 2 — Hough pilot iyileştirmesi

Karşılaştırmada 10 pilot görüntü, 78 kesin referans krater ve daire IoU ≥ 0,5 kullanıldı. Çapı 8 pikselin altındaki etiketler ve `crater_uncertain` birincil ölçüme alınmadı. Ölçümler OpenCV 4.13.0 ile yapıldı. Özgün pilot ölçümleri aynı ortamda yeniden üretildi.

| Profil | TP | FP | FN | Mikro F1 | Sayım MAE | Küçük krater eşleşmesi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Özgün balanced, Canny sonrası kapanış | 6 | 45 | 72 | 0,093 | 5,1 | 1/44 |
| Özgün balanced, Canny öncesi kapanış | 8 | 46 | 70 | 0,121 | 5,2 | 0/44 |
| V2, Canny sonrası kapanış, yarıçap bantları | 12 | 34 | 66 | 0,194 | 4,8 | 7/44 |
| V2, Canny öncesi kapanış, yarıçap bantları | 12 | 35 | 66 | 0,192 | 5,1 | 7/44 |
| **V2, Canny öncesi kapanış, tek yarıçap aralığı** | **12** | **33** | **66** | **0,195** | **4,3** | **9/44** |
| V2, aynı aday üretimi, daha düşük kenar eşiği | 12 | 41 | 66 | 0,183 | 3,9 | 9/44 |
| V2, aynı aday üretimi, kenar eşiği kapalı | 12 | 52 | 66 | 0,169 | 4,6 | 9/44 |

Özgün profilde kaçırılan 43 küçük kraterin tamamı, referans çemberleri kullanılarak ölçüldüğünde %20 kenar desteği eşiğini geçti. Bu sonuç aday üretimini incelemeyi önceliklendirdi. Farklı Hough eşikleri, çözünürlükler, filtreler ve yarıçap bantları denendi. Son profil Hough'u 3× çözünürlükte çalıştırıyor, çemberleri özgün piksel koordinatlarına taşıyor ve kenar desteğini bu koordinatlarda ölçüyor. Yarıçap bantlarıyla yapılan deneme, merkezler arası asgari mesafeyi bant yarıçapına göre de değiştiriyor.

V2 için 0,87 kenar desteği eşiği seçildi. Daha gevşek 0,80 eşiği sayım hatasını azalttı ve sekiz ek yanlış aday üretti. Seçilen eşik konum F1’i ve doğru aday oranını öne çıkarıyor. Profil pilot etiketleri üzerinde seçildi. Bağımsız test ve VLM çıkarımı bekliyor. Seçilen profilin 45 adayından 33'ü referansla eşleşmedi.

## VLM pilotu için girdiler

Aynı görüntü, soru ve model ayarlarıyla şu klasörleri karşılaştırın.

| Koşul | Girdi |
| --- | --- |
| B0 | `inputs/B0/<image_id>/image.png` |
| B2-Hough | `inputs/B2/hough/<image_id>/` |
| B2-Hough, kenar eşiği kapalı | `inputs/B2/hough_unfiltered/<image_id>/` |
| B2-Oracle | `inputs/B2/oracle/<image_id>/` |
| B3-Hough | `inputs/B3/hough/<image_id>/` |
| K1-Hough | `inputs/k1.json` ve `inputs/k1_metrics.csv` |

B0 ve B2 aynı ham görüntüyü kullanır. B2 ve B3, aynı kaynak için aynı geometri metnini kullanır. B3'te görüntü sunumu, işaretler ve kırpımlar birlikte değişir. Önce sayım MAE’sini, konum F1’ini ve ayrıştırma hata oranını ölçün. Hough girdisindeki yanlış adayların model çıktısında tekrar edilip edilmediğini incelerken K1 doğrudan dedektör karşılaştırmasını sağlar. Ayrıştırma sorunlarını tanılamak için ham ve ayrıştırılmış yanıtları birlikte saklayın.

## Yeniden üretim

```powershell
$config = 'configs/detector_pilot_v2.yaml'
$out = 'results/dedektor_gelistirme/pilot_v2'
python -m experiments.hough_pilot --config $config --out "$out/hough"
python -m src.vision.geometry_generator --config $config --hough-pilot "$out/hough" --out "$out/geometry"
python -m experiments.vision_pilot --config $config --geometry "$out/geometry" --unfiltered-hough "$out/hough/unfiltered.json" --out "$out/inputs"
```

Profil ve görüntü düzeyi sonuçları `hough/` altında, gözden geçirilebilecek çember çizimleri `geometry/` altında yer alır. Özgün deney ayarları `configs/detector.yaml` dosyasındadır.
