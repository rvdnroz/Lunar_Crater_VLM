# Büyük ve görüntü sınırında kesilen kraterler

Önceki seçili profil 78 referansın 36’sını buluyordu. Yarıçapı 16 px’yi aşan dört referansın hiçbiri eşleşmedi. Bunlardan ikisi görüntü sınırında belirgin biçimde kesiliyor.

Yeni geçiş mevcut adayları korur. Özgün gri görüntüde 19–55 px yarıçaplarını iki piksel adımla tarar. Halka genişliği yarıçapla büyür. Çember skoru, görüntü içinde gözlenebilen yay oranına göre düzeltilir. Görünen yay çok kısaysa aday elenir. Yeni adayın kenar, radyal gradyan ve kontrast kontrollerini geçmesi gerekir. Görüntü başına en fazla bir aday eklenir.

| Profil | Tüm kraterler | Yarıçap 4–8 px | Yarıçap >8–16 px | Yarıçap >16 px | Yanlış aday | Mikro F1 | Sayım MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Önceki ek tarama | 36/78 | 23/44 | 13/30 | 0/4 | 27 | 0,511 | 3,7 |
| **Görünen yay taraması** | **39/78** | **23/44** | **13/30** | **3/4** | **31** | **0,527** | **4,0** |
| Önceki geniş tarama | 42/78 | 24/44 | 17/30 | 1/4 | 46 | 0,506 | 4,6 |

Eklenen yedi adaydan üçü doğru eşleşti. Görüntü sınırında kesilen iki büyük referans da bunların arasındaydı. Kaçan dördüncü büyük referans için beş aday IoU ve destek eşiklerini karşıladı, ancak halka skor sıralamasında seçilmedi. Görüntü başına sınırı ikiden dörde kadar yükseltmek bu pilotta ek doğru eşleşme getirmedi ve yanlış aday sayısını artırdı.

Sonuçlar ayar seçiminde kullanılan aynı 10 pilot görüntüde, 78 kesin referans ve IoU ≥ 0,5 ile ölçüldü. Büyük alt grup dört örnekten oluşuyor. Bağımsız test ve VLM yanıt ölçümü yapılmadı. [Profil karşılaştırması](hough/comparison.csv)

## Yeniden üretim

```powershell
$config = 'configs/detector_large_pilot.yaml'
$out = 'results/large_pilot'
python -m experiments.hough_pilot --config $config --out "$out/hough"
python -m src.vision.geometry_generator --config $config --hough-pilot "$out/hough" --out "$out/geometry"
python -m experiments.vision_pilot --config $config --geometry "$out/geometry" --out "$out/inputs"
```

`inputs/` altında yeni profil için 110 koşul girdisi ve 10 K1 kaydı bulunur.
