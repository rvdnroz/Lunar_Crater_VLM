# Kaçan kraterlerin teşhisi ve halka taraması

10 pilot görüntüde çapı en az 8 px olan 78 kesin referans krater incelendi. Her referans için ham Hough adayları, kenar filtresi sonrası ve radyal filtre sonrası en iyi daire IoU değeri ölçüldü. Son aşamada değerlendirme protokolündeki bire bir eşleştirme ve IoU ≥ 0,5 uygulandı. Her kraterin kaydı [aşama tablosunda](reference_trace.csv).

| Hough-only sonucu | Referans |
| --- | ---: |
| Eşleşti | 15 |
| En yakın ham adayın IoU’su 0,2’nin altında | 53 |
| En yakın ham adayın IoU’su 0,2–0,5 aralığında, üst sınır hariç | 7 |
| Kenar filtresinde elendi | 0 |
| Radyal filtrede elendi | 3 |
| Tekilleştirme veya bire bir eşleştirmede kaybedildi | 0 |

Kaçan 63 kraterden 60’ında Hough, filtrelerden önce bile IoU ≥ 0,5 bir aday üretmedi. Bu 60 kraterin 23’ü, destek doğrudan etiketli merkez ve yarıçapta ölçüldüğünde hem kenar hem radyal eşiği geçiyor. İlk 53 kraterin 34’ü küçük krater grubunda (8–16 px çap). Altı referans görüntü sınırında kesilmiş ve altısı da aday üretiminde kaybedilmiş. Yarıçap ayarı bütün referansları kapsıyor. Bu ölçüm kaybın hangi aşamada oluştuğunu gösterir. Her referans için gölge, doku veya kenar parçalanmasının etkisi ayrıca ölçülmedi.

Son filtreler kapalıyken Hough’a farklı ön işleme aşamalarını vererek aday kapsamı da ölçüldü. Özgün gri görüntü 7, 3× gri görüntü 9, CLAHE 11, Gauss sonrası 13 ve kapanış sonrası 18 referansı kapsadı. Kapanış sonrası Hough dairesellik eşiğini 0,60’tan 0,45’e düşürmek ham aday sayısını 128’den 418’e çıkardı ve 17 referansı kapsadı. Asgari merkez mesafesini 4 px’den 2 px’ye indirmek kapsamı 24’e, aday sayısını 373’e çıkardı. Buradaki kapsam, her referansın ham havuzda en az bir IoU ≥ 0,5 adayı olmasıdır.

## Aday üretimindeki değişiklik

Halka taraması, özgün gri görüntüde farklı yarıçaplardaki Sobel gradyanlarını inceler. Çember boyunca yarıçap yönüyle uyumlu gradyanları ve aydınlık–karanlık örüntüsünün tutarlılığını puanlar. Ayrı kenar ve radyal destek kontrollerinden geçen yerel tepe noktaları, mevcut Hough adaylarıyla IoU üzerinden tekilleştirilir. Seçilen profil görüntü başına en fazla dört yeni aday ekler. Seçilen profille önceki 15 eşleşme korundu, hiç yakın Hough adayı olmayan 11 referans ve radyal filtrede kaybedilen bir referans geri kazanıldı.

| Profil | TP | FP | FN | Mikro kesinlik | Mikro duyarlılık | Mikro F1 | Sayım MAE | Küçük krater |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hough-only (V4) | 15 | 21 | 63 | %41,7 | %19,2 | 0,263 | 5,4 | 9/44 |
| **Hough + halka, sıkı** | **27** | **39** | **51** | **%40,9** | **%34,6** | **0,375** | **4,0** | **18/44** |
| Hough + halka, geniş | 33 | 56 | 45 | %37,1 | %42,3 | 0,395 | 5,1 | 23/44 |

Sıkı profil, VLM’ye verilen adayların kesinliğini ve sayım hatasını gözetmek için seçildi. Geniş profil daha çok krater buluyor ve daha çok yanlış aday üretiyor. Her iki profil aynı 10 pilot görüntüde ayarlandı ve ölçüldü. Ölçümlerde OpenCV 4.13.0 kullanıldı. Bağımsız test ve VLM yanıt ölçümü yapılmadı. [Ayrıntılı profil karşılaştırması](hough/comparison.csv)

## Yeniden üretim

```powershell
$config = 'configs/detector_ring_pilot.yaml'
$out = 'results/dedektor_gelistirme/ring_pilot'
python -m experiments.hough_pilot --config $config --out "$out/hough"
python -m src.vision.geometry_generator --config $config --hough-pilot "$out/hough" --out "$out/geometry"
python -m experiments.vision_pilot --config $config --geometry "$out/geometry" --out "$out/inputs"
python -m experiments.hough_diagnosis --compare "$out/geometry/hough.json"
```

`inputs/` altında 110 koşul girdisi ve 10 doğrudan K1 kaydı yer alır. Hough-only ve iki halka profili aynı şemadaki geometri kayıtları olarak `hough/` altında bulunur. Mevcut koşul şemasında bu kayıtların kaynak alanı `hough` değerini kullanır.
