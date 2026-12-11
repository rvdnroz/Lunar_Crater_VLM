"""v3 duyarlılık ve keşfedici analiz (sonradan eklendi; ham kayıtlar değiştirilmez).

1) Sayımda 1000'den büyük yanıtı (124 basamaklı tek kayıt) ayrıştırma hatası sayıp değerlendirmeyi tekrarlar.
2) Görüntü düzeyinde eşleştirilmiş keşfedici karşılaştırmalar: B3-K2 (görüntünün katkısı), B3-K1 (modelin katkısı).
"""
import glob
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

OUT = Path("results/metrics/test_v3_duyarlilik")

with tempfile.TemporaryDirectory() as tmp:
    changed = []
    for path in sorted(glob.glob("results/predictions/test_v3/*.jsonl")):
        lines = []
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r["question_type"] == "count" and (r["parsed_response"] or {}).get("sayi", 0) > 1000:
                changed.append((r["run_id"], r["image_id"]))
                r["parsed_response"], r["parse_status"] = None, "schema_error"
                line = json.dumps(r, ensure_ascii=False) + "\n"
            lines.append(line)
        (Path(tmp) / Path(path).name).write_text("".join(lines), encoding="utf-8")
    subprocess.run([sys.executable, "-m", "src.evaluation.run_evaluation", "--records", f"{tmp}/*.jsonl",
                    "--reference", "data/annotations/annotations.json",
                    "--geometry", "hough=results/geometry/hough.json", "corrupted=results/geometry/corrupted.json",
                    "--out", str(OUT)], check=True)
subprocess.run([sys.executable, "-m", "src.evaluation.report_figures", "--tables", str(OUT),
                "--out", "results/figures_vlm/v3_duyarlilik"], check=True)
print("ayrıştırma hatası sayılan kayıtlar:", changed)

m = pd.read_csv(OUT / "image_metrics.csv")
m = m[m["policy"].str.startswith("empty") & (m["question_type"] == "location")]
f1 = m.pivot_table(index="image_id", columns="arm", values="f1")
rows = []
for a, b in [("B3-oracle", "K2-oracle"), ("B3-hough", "K2-hough"), ("B3-corrupted", "K2-corrupted"),
             ("B3-hough", "K1-hough"), ("B2-hough", "K1-hough")]:
    d = (f1[a] - f1[b]).dropna()
    rows.append({"a": a, "b": b, "n": len(d), "ort_f1_a": f1.loc[d.index, a].mean(),
                 "ort_f1_b": f1.loc[d.index, b].mean(), "ort_fark": d.mean(),
                 "a_iyi": int((d > 0).sum()), "b_iyi": int((d < 0).sum()),
                 "p_wilcoxon_duzeltmesiz": wilcoxon(d).pvalue if (d != 0).any() else 1.0})
table = pd.DataFrame(rows)
table.to_csv(OUT / "kesfedici_eslestirilmis.csv", index=False)
print(table.to_string(index=False))
