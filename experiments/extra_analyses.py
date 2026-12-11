"""Öneride sözü verilen ikincil analizler: yumuşak eşleşme (§2.7), alt gruplar (İP5), süre/bellek (İP2).

Yeni model çalıştırmaz; kayıtlı test yanıtlarını yeniden değerlendirir. Tüm testler keşfedicidir.
"""
import glob
import json
from pathlib import Path

import pandas as pd

from src.dataset.annotation_utils import load_records
from src.evaluation import metrics as M
from src.evaluation import run_evaluation as R

OUT = Path("results/metrics/ikincil")
EXPERIMENTS = {  # ad: (tahmin klasörü, Hough geometrisi)
    "llava_v3": ("results/predictions/test_v3", "results/geometry/hough.json"),
    "llava_v4": ("results/predictions/test_v4", "results/final_detector/test/large_arc.json"),
    "qwen": ("results/predictions/test_qwen", "results/final_detector/test/large_arc.json"),
}

_image, _sub = M.evaluate_image, M.subgroup_recall_counts


def soft_image(ref, pred=None, *a, **kw):
    if pred is not None and getattr(pred, "ndim", 0) == 2 and pred.shape[1] == 3:
        kw["method"] = "soft"
    return _image(ref, pred, *a, **kw)


def soft_sub(ref, pred=None, method="iou", **kw):
    return _sub(ref, pred, "soft" if method == "iou" else method, **kw)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reference = load_records("data/annotations/annotations.json")
    corrupted = load_records("results/geometry/corrupted.json")
    resources = []
    for name, (folder, hough_path) in EXPERIMENTS.items():
        files = sorted(glob.glob(f"{folder}/*.jsonl"))
        if name == "llava_v4":  # v4 yalnız Hough kollarını yeniden koşturdu; diğer kollar v3 ile aynı
            files += [f for f in sorted(glob.glob("results/predictions/test_v3/*.jsonl")) if "hough" not in f]
        df = R.read_jsonl(files)
        hough = load_records(hough_path)
        geometry = {"hough": hough, "corrupted": corrupted}
        for method, funcs in {"iou": (_image, _sub), "yumusak": (soft_image, soft_sub)}.items():
            R.evaluate_image, R.subgroup_recall_counts = funcs
            m, sub = R.evaluate_records(df, reference, geometry)
            k1, k1_sub = R.evaluate_k1(reference, hough)
            m, sub = pd.concat([m, k1]), pd.concat([sub, k1_sub])
            R.summary_table(m).to_csv(OUT / f"{name}_{method}_summary.csv", index=False)
            R.subgroup_table(sub).to_csv(OUT / f"{name}_{method}_subgroups.csv", index=False)
            R.confirmatory_table(m).to_csv(OUT / f"{name}_{method}_testler.csv", index=False)
        for f in files:
            if name == "llava_v4" and "test_v3" in f:
                continue
            rows = pd.DataFrame([json.loads(l) for l in open(f)])
            resources.append(rows[["run_id", "question_type", "latency_ms", "peak_vram_mb", "peak_ram_mb"]].assign(deney=name))
    r = pd.concat(resources)
    table = r.groupby(["deney", "question_type"]).agg(
        n=("latency_ms", "size"), sure_ortanca_s=("latency_ms", lambda s: s.median() / 1000),
        sure_p95_s=("latency_ms", lambda s: s.quantile(0.95) / 1000),
        vram_tepe_gb=("peak_vram_mb", lambda s: s.max() / 1024), ram_tepe_gb=("peak_ram_mb", lambda s: s.max() / 1024))
    table.round(2).to_csv(OUT / "sure_bellek.csv")
    print(table.round(2).to_string())


if __name__ == "__main__":
    main()
