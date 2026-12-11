# Dedektör filtresi ve geliştirme kümesi

Ölçümler mevcut 10 pilot görüntüde, 78 kesin krater ve daire IoU ≥ 0,5 ile yapıldı. V3, Hough dairesellik eşiğini 0,70'ten 0,60'a indiriyor ve kenar desteğine ek olarak radyal Sobel gradyan desteği arıyor. Bu filtre, çember çevresindeki görünür açılarda parlaklık değişiminin yarıçap yönüne yakın olup olmadığını ölçüyor.

| Pilot koşulu | TP | FP | FN | Mikro F1 | Sayım MAE | Küçük krater |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V2 | 12 | 33 | 66 | 0,195 | 4,3 | 9/44 |
| V2 + radyal filtre | 12 | 21 | 66 | 0,216 | 4,9 | 9/44 |
| Geniş aday havuzu, iki filtre de kapalı | 16 | 111 | 62 | 0,156 | 7,3 | 11/44 |
| Geniş aday havuzu, yalnız kenar filtresi | 15 | 68 | 63 | 0,186 | 4,3 | 10/44 |
| **V3, geniş aday havuzu + iki filtre** | **14** | **35** | **64** | **0,220** | **4,1** | **10/44** |
| V3, gevşek kenar eşiği | 15 | 44 | 63 | 0,219 | 3,9 | 11/44 |

Geniş havuz, tekilleştirmeden sonra ve kenar ile radyal filtreler kapalıyken 127 aday üretti. Yalnızca 16 referansın bu havuzda IoU ≥ 0,5 olan bir adayı vardı. Mevcut aday üretimiyle yalnızca filtre değiştirmek kalan 62 referansı kurtaramıyor. V3, pilot mikro F1’ini öne çıkaran profildir. Yanlış ipucunu azaltmak öncelikse V2 + radyal filtre aynı pilotta 21 yanlış aday üretti.

## Ek görüntüler

[Aday listesi](../../data/metadata/development_candidates.csv) 40 farklı LROC karosundan 27 geliştirme ve 13 doğrulama adayı içerir. Adaylar mevcut pilot ve test karoları dışından, aydınlatma ve tahmini yoğunluk katmanlarına göre seçildi. Nihai 150 görüntü özgün manifestte tutuldu. CSV, aday kimlikleri ve parquet kaynaklarını içerir. PNG ve LabelMe dosyaları yerelde eksik. Bu 40 aday henüz ölçümlere dahil edilmedi.

LUCID stage2 parquet dosyaları erişilebilir olduğunda proje kökünden:

```powershell
python -m src.dataset.lucid download --configs stage2_qa
python -m src.dataset.lucid extract --selection data/metadata/development_candidates.csv --out data/development/images
```

LabelMe etiketleri `data/development/labels/<image_id>.json` yoluna yerleştirildiğinde:

```powershell
$manifest = 'data/metadata/development_candidates.csv'
$config = 'configs/detector_pilot_v3.yaml'
python -m experiments.hough_pilot --manifest $manifest --split development --labels data/development/labels --config $config --out results/development
python -m experiments.hough_pilot --manifest $manifest --split validation --labels data/development/labels --config $config --out results/development_validation
```

İlk çalıştırmayla profili seçip sabitleyin. İkinci çalıştırmada seçilen profilin doğrulama performansını raporlayın. Nihai test etiketleri profil seçiminde kullanılmaz.

Pilot VLM girdileri `inputs/` altında hazır. V3'ün filtreli ve filtresiz geometri metinleri sırasıyla `inputs/B2/hough` ve `inputs/B2/hough_unfiltered` dizinlerinde yer alır. VLM çıkarım metrikleri henüz mevcut değil.
