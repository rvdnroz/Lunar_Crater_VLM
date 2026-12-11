# Ara rapor — v3 deneyi (2026-12-10)

LLaVA-1.5-13B (4bit), prompt v3.0, 150 test görüntüsü, 14 koşul × 600 = 8.400 soru, RTX 5090.
Ay'a özel LLaVA-LE için yayımlanmış ağırlık bulunamadığından genel amaçlı model kullanıldı.

## Ana bulgular (konum mikro F1)

| Girdi | Doğru (oracle) geometri | Hough | Bozulmuş |
|---|---:|---:|---:|
| B1: işaretli görüntü | 0,004 | 0,008 | 0,005 |
| B2: görüntü + geometri metni | 0,379 | 0,056 | 0,066 |
| B3: görüntü + kırpımlar + metin | 0,393 | 0,067 | 0,076 |
| K2: gri görüntü + metin | 0,355 | 0,062 | 0,041 |

Geometrisiz B0: 0,001. Yalnız dedektör (K1, model yok): 0,084.

1. Model geometriyi metinden kullanıyor, görsel işaretlerden kullanamıyor (B1 sıfıra yakın).
2. Hough geometrisiyle model, dedektörün kendisinden kötü.
3. Gerçek görüntünün katkısı küçük (aşağıdaki keşfedici karşılaştırma).
4. Sayımda model verilen aday sayısını yazıyor: oracle ve bozulmuş koşullarda hata 0,0.

## Doğrulayıcı testler

| Test | Karşılaştırma, ölçüt | Fark [%95 GA] ¹ | p (Holm) | H0 reddi |
|---|---|---|---:|---|
| H1a | B2-hough − B0, sayım hatası | −2,07 [−5,27; 0,59] | 4e-05 | evet |
| H1b | B2-hough − B0, F1 | +0,051 [0,040; 0,062] | 7e-12 | evet |
| H1c | B3-hough − B0, sayım hatası | −1,75 [−5,03; 0,96] | 2e-05 | evet |
| H1d | B3-hough − B0, F1 | +0,060 [0,049; 0,071] | 2e-13 | evet |
| H2a | B2-hough − B0, uydurma göstergesi | −0,02 [−0,053; 0,013] | 0,91 | hayır |
| H2b | B3-hough − B0, uydurma göstergesi | −0,08 [−0,133; −0,033] | 0,013 | evet |
| H3a | B3-oracle − B3-hough, sayım hatası | −11,84 [−13,01; −10,72] | 3e-25 | evet |
| H3b | B3-oracle − B3-corrupted, sayım hatası | 0 | 1 | hayır |
| H3c | B3-hough − B3-corrupted, sayım hatası | +11,84 [10,72; 13,01] | 3e-25 | evet |

¹ Duyarlılık analizi değerleri. H1a ve H1c'de sıralamaya dayalı Wilcoxon anlamlı, ancak ortalama farkın güven aralığı sıfırı içeriyor.
Sayım iyileşmesi bu yüzden temkinli yorumlanmalı.

## Keşfedici karşılaştırmalar (sonradan eklendi, çoklu test düzeltmesi yok)

Görüntü başına F1 ortalaması (makro; üstteki mikro F1'den farklıdır).

| a − b | Ort. F1 a / b | a iyi / b iyi (görüntü) | Wilcoxon p |
|---|---|---|---:|
| B3-oracle − K2-oracle | 0,456 / 0,422 | 69 / 47 | 0,006 |
| B3-hough − K2-hough | 0,062 / 0,058 | 18 / 16 | 0,45 |
| B3-corrupted − K2-corrupted | 0,058 / 0,030 | 41 / 18 | 0,001 |
| B3-hough − K1-hough | 0,062 / 0,074 | 14 / 31 | 9e-05 |
| B2-hough − K1-hough | 0,052 / 0,074 | 13 / 41 | 6e-08 |

## Sınırlılıklar ve açık sorunlar

- `B0-v3` sayım sorusunda bir görüntü (`S17.400_W14.500_r02_c05`) için 124 basamaklı sayı üretildi ve ayrıştırıcı kabul etti.
  Birincil tablolar (`results/metrics/test_v3`) değiştirilmedi. Duyarlılık analizinde bu tek kayıt ayrıştırma hatası sayıldı.
- 23 yanıt (%0,27) yeniden sorgudan sonra da şemaya uymadı.
- Bozulmuş geometri krater sayısını değiştirmiyor; H3b sayım üzerinden bozulmayı ölçemiyor.
- Bulgular tek bir model ve tek bir prompt sürümü içindir.

## Ek duyarlılık analizi: tekrar döngüsü (sonradan yapıldı)

LLaVA uzun krater listelerinde aynı öğeleri tekrar yazıyor. test_v3'te B2/B3/K2-oracle'da yarıda kesilen 178 konum cevabının 175'i böyle. Birebir aynı (x, y, r) öğeleri silinince (toplam 3.750 öğe):

| Koşul | Konum mikro F1 (asıl) | Tekrarsız |
|---|---:|---:|
| B2-oracle | 0,379 | 0,427 |
| B3-oracle | 0,393 | 0,443 |
| K2-oracle | 0,355 | 0,407 |
| B3-hough | 0,067 | 0,069 |

- B3-oracle'da kesinlik 0,50 → 0,72; duyarlılık değişmiyor (0,32). Konum listesinden sayım hatası artıyor (6,9 → 9,8), çünkü eksik kraterler görünür oluyor.
- 9 doğrulayıcı testin hiçbirinde karar değişmiyor.
- Asıl sonuç v3 tablolarıdır. Üretim: `python -m experiments.dedup_sensitivity`, çıktı `results/metrics/test_v3_tekrarsiz/`.

**Qwen için not:** B2/B3/K2-oracle konum cevaplarının 150'de 56–60'ı yarıda kesildi. Burada neden tekrar değil, 768 token sınırıdır (yalnız 1 cevapta döngü). Qwen oracle skorları bu yüzden olduğundan düşük olabilir.

## Kanıt

- `results/predictions/test_v3/`, `results/metrics/test_v3/`, `results/figures_vlm/v3/`
- `results/metrics/test_v3_duyarlilik/`, `results/figures_vlm/v3_duyarlilik/`
- Yeniden üretim: `python -m experiments.sensitivity_v3`

## Süren ek deneyler

- **v4:** yeni dedektör (`large_arc`, Öğrenci 2) ile 5 Hough koşulu. Not: profil, test kümesi karşılaştırmasına bakılarak seçilmiş.
- **Qwen3-VL-8B:** aynı 14 koşul ve promptlar. Önerideki model kapsamının dışında, ek deney olarak raporlanacak.

## Ek: Qwen3-VL-8B testi tamamlandı (ek deney, ön kayıt dışı)

- Koşu 07:07 (+03) çıkış kodu 0 ile bitti. 14 koşul × 600 kayıt, eksik 0, başarısız 25/8400 (yeniden denemeden sonra). "Başarısız = 0" ölçütü sağlanmadı.
- Konum mikro F1: B0 0,024; B1-oracle 0,011; B3-oracle 0,915; K2-oracle 0,915; B3-hough 0,221; K2-hough 0,221; K1 0,221.
- Kopyalama oranı 0,996–1,000. Görüntülü (B3) ve görüntüsüz (K2) konum F1 aynı: konum başarısı geometri metnini kopyalamaktan geliyor.
- Sayım MAE: B0 12,51; B1-oracle 2,72 (yalnız işaretli görüntü); B3-oracle 1,31; K2-oracle 0,76.
- Halüsinasyonlu görüntü payı: B0 0,427; B2-hough 0,927; B3-hough 0,967. H2a/H2b reddedildi ama fark hipotezin ters yönünde (geometri halüsinasyonu artırıyor).
- H1a reddedilemedi; H1b, H1c, H1d, H3a, H3b, H3c reddedildi.
- Kanıt: `results/metrics/test_qwen/`, `results/predictions/test_qwen/`, `results/logs/test_qwen/`, `results/figures_vlm/qwen/`.
