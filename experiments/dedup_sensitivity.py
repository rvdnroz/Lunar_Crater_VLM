"""Sonradan yapılan duyarlılık analizi: konum cevaplarındaki birebir tekrarlar silinir.

Neden: LLaVA uzun listelerde aynı kraterleri tekrar yazıyor. Asıl sonuç değişmez;
bu tablo yalnız tekrarların skora etkisini gösterir. GPU gerekmez.
Kullanım: python -m experiments.dedup_sensitivity
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

SOURCE = Path("results/predictions/test_v3")
OUT = Path("results/metrics/test_v3_tekrarsiz")


def dedup(record: dict) -> int:
    """Konum cevabındaki aynı (x, y, r) öğelerinin ilkini tutar; silinen sayısını döndürür."""
    parsed = record.get("parsed_response")
    if record["question_type"] != "location" or not isinstance(parsed, dict):
        return 0
    craters = parsed.get("craters")
    if not isinstance(craters, list):
        return 0
    unique = []
    for crater in craters:
        if crater not in unique:
            unique.append(crater)
    parsed["craters"] = unique
    return len(craters) - len(unique)


def main() -> None:
    removed = 0
    with tempfile.TemporaryDirectory() as tmp:
        for path in sorted(SOURCE.glob("*.jsonl")):
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
            removed += sum(dedup(record) for record in records)
            (Path(tmp) / path.name).write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
            )
        subprocess.run(
            [sys.executable, "-m", "src.evaluation.run_evaluation",
             "--records", f"{tmp}/*.jsonl",
             "--reference", "data/annotations/annotations.json",
             "--geometry", "hough=results/geometry/hough.json", "corrupted=results/geometry/corrupted.json",
             "--out", str(OUT)],
            check=True,
        )
    print(f"Silinen tekrar: {removed}")


if __name__ == "__main__":
    main()
