# Dış veri kaynakları (yalnız ek deney: CNN dedektörü)

Kopyaları `data/ek_veri/` altındadır. Asıl deneylerde kullanılmaz.

| Klasör | İçerik |
|---|---|
| `data/ek_veri/hazir_veri/el_etiketli/` | 767 görüntü, 12.507 kutu (elle etiketli) |
| `data/ek_veri/hazir_veri/robbins/` | 3.000 görüntü, 121.214 kutu (katalogdan otomatik) |
| `data/ek_veri/parca_1/`, `parca_2/` | 40 + 40 etiketsiz görüntü; kurallar `data/ek_veri/OKU.txt` |

Atıf zorunludur: R. Del Prete (doi:10.5281/zenodo.10807399, CC BY 4.0); Robbins (2019), doi:10.1029/2018JE005592; görüntüler NASA/GSFC/Arizona State University. Ayrıntı her veri klasörünün `README.md` dosyasında.

| Veri | Bağlantı | Lisans (kaynağın beyanı) |
|---|---|---|
| Elle etiketli LRO görüntüleri (R. Del Prete, "LRO Craters (COCO)", doi:10.5281/zenodo.10807399) | https://huggingface.co/datasets/mvdelibas/ay-krater-el-etiketli-lro-v1 | CC BY 4.0 |
| LRO WAC karoları, Robbins (2019) kataloğu etiketleri | https://huggingface.co/datasets/mvdelibas/ay-krater-lro-wac-robbins-v1 | CC0 1.0 |

Kullanım: `experiments/filter_external.py`, `experiments/train_detector.py`.
Robbins karolarının test bölgeleriyle coğrafi örtüşmesi denetlenmedi.
