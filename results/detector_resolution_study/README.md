# Hough filtrelerinin çözünürlük, boyut ve IoU karşılaştırması

**Karar.** Eski LUCID testinde 224 px ile elde edilen %5,22–%7,17 duyarlılık, bu iki profilin tek başına güvenilir krater envanteri üretmesi için düşük. Aday listesinin temizliği öncelikliyse, 224 px `broader_radial` daha az adayla filtresiz profile yakın F1 veriyor. Kapsama öncelikliyse `unfiltered` daha fazla referansı yakalıyor. **224 px** iki ayrı dış doğrulama kaynağında iki profilin ortalaması alındığında en iyi ortak çözünürlük.

## 1. Çözünürlük

IoU 0,50’de mikro F1 değerleri. Yüzdeler her veri setinin kendi etiketlerine göre hesaplandı.

| Veri ve profil | 224 px | 448 px | 672 px |
|---|---:|---:|---:|
| Özgün LUCID test · filtresiz | 8,19 | **8,44** | 8,40 |
| Özgün LUCID test · radyal | **8,01** | 5,84 | 2,62 |
| Elle etiketli dış LRO doğrulama · filtresiz | 13,01 | **14,03** | 12,99 |
| Elle etiketli dış LRO doğrulama · radyal | **15,13** | 14,79 | 11,72 |
| Robbins test · filtresiz | **12,74** | 11,58 | 10,67 |
| Robbins test · radyal | **11,46** | 8,86 | 6,67 |

Özgün LUCID görüntüleri 224 px, elle etiketli LRO 512 px, Robbins 640 px. Her çözünürlük doğrudan eldeki özgün dosyadan üretildi. Dış setlerde 448 px daha fazla özgün örneği koruyor. LUCID’de 448 ve 672 px ile dış setlerde 672 px enterpolasyon içeriyor. Büyütme yeni görüntü detayı sağlamıyor.

Aday aramasının Hough çalışma ızgarası 672 px’de sabitlendi. 224, 448 ve 672 px girdiler sırasıyla 3×, 1,5× ve 1× iç ölçek kullandı. Girdi uzayında arama yarıçapı 4–55, 8–110 ve 12–165 px, merkez uzaklığı 4, 8 ve 12 px, kenar toleransı 1,5, 3 ve 4,5 px olarak ölçeklendi. Kenar ve radyal Sobel desteği ilgili girdi çözünürlüğünde ölçüldü. Radyal filtrenin Sobel çekirdeği ve örnekleme komşuluğu kendi piksel biriminde sabit kaldı. Bu nedenle yüksek çözünürlükteki radyal düşüş, bu sabit filtre ayarının davranışını da içeriyor.

Geliştirme çalıştırması iki dış setin eğitim ve doğrulama bölümlerini kapsadı. Çözünürlük sıralamasında, iki dış doğrulama kaynağının IoU 0,50 mikro F1 değerlerine eşit ağırlık verildi. Filtresiz profil için 448 px (%12,16) ile 224 px (%12,07) arasındaki fark küçüktü. Radyal profil 224 px’de (%12,64) 448 px’in (%11,58) önündeydi. Sıralama kaydedildikten sonra özgün LUCID ve Robbins test bölümleri işlendi.

[Çözünürlük grafiği](resolution.svg) · [Birincil metrikler](primary_metrics.csv) · [Doğrulama sıralaması](development_selection.csv) · [Ölçekler](parameters.json)

## 2. Krater boyutu

Boyutlar 224 px eşdeğer görüntüde çapla tanımlandı. Küçük 16 px altı, orta 16–32 px, büyük 32 px üstü. Eşleşen adaylar referans çapına, eşleşmeyen adaylar tahmin çapına göre gruplandı. Kaçan kraterler referans çapıyla sayıldı.

Özgün LUCID testinde 224 px radyal profil, küçük krater grubunda kesinliği %7,74’ten %14,01’e ve F1’i %9,48’den %11,55’e çıkardı. Duyarlılık %12,23’ten %9,83’e indi. Büyük kraterlerde her iki profil de zayıftı. Filtresiz profil 725 referanstan 17’sini, radyal profil 8’ini yakaladı. Elle etiketli dış doğrulamada radyal profil orta boy F1’i %25,25’ten %34,82’ye yükseltti. Robbins testte filtresiz profil her üç boyut grubunda daha yüksek F1 verdi.

[Boyut grafiği](size.svg) · [Boyut bazında kesinlik, duyarlılık ve F1](size_metrics.csv)

## 3. IoU duyarlılığı ve düşük recall

IoU 0,50 birincil eşik olarak korundu. Daireler, projedeki bire bir Macar eşleştirmesiyle atandı ve ardından 0,25, 0,50 ve 0,75 eşikleri uygulandı. Özgün LUCID testinde 224 px filtresiz profilin F1’i eşik sırasıyla %16,80, %8,19 ve %1,46 oldu. Radyal profil %13,49, %8,01 ve %1,61 verdi.

- **Aday kapsaması sınırlı.** Özgün LUCID testinde 224 px filtresiz profilin kaçırdığı 2.473 referansın 2.251’inde (%91,0) hiçbir aday IoU 0,25’e ulaşmadı. Katalog testinde oran 14.814/15.553 (%95,2). Yalnızca eşleştirme eşiğini gevşetmek bu kaçakları çözmüyor.
- **Konum ve yarıçap uyumu da sınırlı.** LUCID’de filtresiz profilin 221 kaçırdığı referansta en iyi aday IoU 0,25–0,50 aralığında kaldı.
- **Ölçek ve sınır etkileri var.** Robbins testte 224 px filtresiz profilin kaçırdığı 3.708 referans nominal yarıçap aralığının dışında. LUCID testte 1.016 kaçırılan referans dairesi görüntü sınırına temas ediyor. Sınır teması bir gösterge, tek başına kaçırma nedeni sayılmadı. Robbins etiketleri katalogdan türetildiği için eşleşmeyen adayların bir bölümü katalog kapsamı dışındaki kraterler olabilir.
- **Radyal filtre kapsamı daraltıyor.** Özgün LUCID testinde 224 px’de aday sayısı 2.002’den 805’e, kesinlik %9,54’ten %17,27’ye ve duyarlılık %7,17’den %5,22’ye değişti. 672 px radyal profilde kesinlik %42,86’ya yükselirken duyarlılık %1,35’e düştü.

Etiketsiz 80 ek LUCID görüntüsü de işlendi. 224 px’de filtresiz profil 979, radyal profil 381 aday verdi. Bu görüntüler için aday sayıları ve sıfır adaylı görüntü sayıları kaydedildi.

[IoU grafiği](iou.svg) · [Tüm IoU sonuçları](iou_metrics.csv) · [Testteki kaçırma dökümü](recall_diagnostics_heldout.csv) · [Görüntü ve aday sayıları](acquisition_heldout.csv)

## Yeniden üretim

```powershell
.\.venv\Scripts\python.exe -m experiments.detector_resolution_study --stage development --workers 12 --out results/detector_resolution_study_repeat
.\.venv\Scripts\python.exe -m experiments.detector_resolution_study --stage heldout --workers 12 --out results/detector_resolution_study_repeat
.\.venv\Scripts\python.exe -m experiments.plot_detector_resolution --out results/detector_resolution_study_repeat
```

Mevcut tablolar ve grafikler `python -m experiments.plot_detector_resolution` ile yeniden üretilebilir.
