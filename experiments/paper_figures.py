"""Makale için Hough karşılaştırma tablosu (İP3) ve sabit kuralla seçilmiş örnek şekli (İP2/İP5)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.dataset.annotation_utils import craters_to_pixels, load_records
from src.evaluation.matching import match_iou
from src.evaluation.run_evaluation import _craters_px, read_jsonl

OUT = Path("results/metrics/ikincil")


def score(ref_records, det_records):
    tp = n_pred = n_ref = 0
    center, count = [], []
    for image_id, ref_rec in ref_records.items():
        if image_id not in det_records:
            continue
        ref, pred = craters_to_pixels(ref_rec), craters_to_pixels(det_records[image_id])
        m = match_iou(pred, ref)
        tp, n_pred, n_ref = tp + m.tp, n_pred + m.n_pred, n_ref + len(ref)
        center += [float(np.hypot(*(pred[i, :2] - ref[j, :2]))) for i, j in m.pairs]
        count.append(abs(len(pred) - len(ref)))
    return {"goruntu": len(count), "kesinlik": tp / max(n_pred, 1), "duyarlilik": tp / max(n_ref, 1),
            "F1": 2 * tp / max(n_pred + n_ref, 1), "merkez_hatasi_px": np.mean(center), "sayim_MAE": np.mean(count)}


def main() -> None:
    test_ref = load_records("data/annotations/annotations.json")
    rows = [{"kume": "pilot", "profil": p, **{k: r[v] for k, v in {
        "goruntu": "n_images", "kesinlik": "micro_precision", "duyarlilik": "micro_recall", "F1": "micro_f1",
        "merkez_hatasi_px": "center_error_mean_px", "sayim_MAE": "count_mae"}.items()}}
        for p, r in ((r.profile, r._asdict()) for r in pd.read_csv("results/dedektor_gelistirme/hough_pilot/comparison.csv").itertuples())]
    for label, path in {"ilk profil (ana deney, v3)": "results/geometry/hough.json",
                        "large_arc (sonradan, v4 ve Qwen)": "results/final_detector/test/large_arc.json"}.items():
        rows.append({"kume": "test", "profil": label, **score(test_ref, load_records(path))})
    t = pd.DataFrame(rows).round(3)
    t.to_csv(OUT / "hough_profilleri.csv", index=False)
    print(t.to_string(index=False))

    # Örnek şekli: referans krater sayısına göre sıralı test görüntülerinin %20, %50, %80 sırasındakiler
    order = sorted(test_ref, key=lambda i: (len(test_ref[i]["craters"]), i))
    ids = [order[int(q * (len(order) - 1))] for q in (0.2, 0.5, 0.8)]
    hough = load_records("results/geometry/hough.json")
    preds = {}
    for name, f in {"LLaVA B0": "test_v3/B0-v3", "LLaVA B3-oracle": "test_v3/B3-oracle-v3",
                    "LLaVA B3-Hough": "test_v3/B3-hough-v3"}.items():
        df = read_jsonl([f"results/predictions/{f}.jsonl"])
        preds[name] = {r.image_id: r for r in df[df.question_type == "location"].itertuples()}
    cols = ["Referans", "Hough (ilk profil)", *preds]
    fig, axes = plt.subplots(len(ids), len(cols), figsize=(3 * len(cols), 3.1 * len(ids)))
    for row, image_id in enumerate(ids):
        im = Image.open(f"data/images/{image_id}.png").convert("L")
        for col, name in enumerate(cols):
            ax = axes[row, col]
            ax.imshow(im, cmap="gray")
            ax.set_xticks([]), ax.set_yticks([])
            if name == "Referans":
                circles = craters_to_pixels(test_ref[image_id])
            elif name.startswith("Hough"):
                circles = craters_to_pixels(hough[image_id])
            else:
                rec = preds[name].get(image_id)
                try:
                    circles = _craters_px(rec.parsed_response, im.width, im.height)
                except (ValueError, KeyError, TypeError, AttributeError):
                    circles = np.zeros((0, 3))
            for c in circles:
                radius = c[2] if len(c) > 2 else 3
                ax.add_patch(plt.Circle((c[0], c[1]), radius, fill=False, lw=1.2,
                                        color="#2ca02c" if name == "Referans" else "#ff7f0e"))
            ax.set_xlim(0, im.width), ax.set_ylim(im.height, 0)
            if row == 0:
                ax.set_title(name, fontsize=11)
            ax.set_xlabel(f"{len(circles)} krater", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "ornek_sekil.png", dpi=170)


if __name__ == "__main__":
    main()
