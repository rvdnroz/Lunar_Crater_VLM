# Dış veri kaynakları (yalnız ek deney: CNN dedektörü)

Bu veriler depoda tutulmaz. Asıl deneylerde kullanılmaz.

| Veri | Bağlantı | Lisans (kaynağın beyanı) |
|---|---|---|
| Elle etiketli LRO görüntüleri (R. Del Prete, "LRO Craters (COCO)", doi:10.5281/zenodo.10807399) | https://huggingface.co/datasets/mvdelibas/ay-krater-el-etiketli-lro-v1 | CC BY 4.0 |
| LRO WAC karoları, Robbins (2019) kataloğu etiketleri | https://huggingface.co/datasets/mvdelibas/ay-krater-lro-wac-robbins-v1 | CC0 1.0 |

Kullanım: `experiments/filter_external.py`, `experiments/train_detector.py`.
Robbins karolarının test bölgeleriyle coğrafi örtüşmesi denetlenmedi.
