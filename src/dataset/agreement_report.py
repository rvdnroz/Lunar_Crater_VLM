"""Kör tekrar tutarlılık raporu (D12).

İlk etiketler (``annotations.json``) ile kör tekrar etiketleri (Roboflow YOLO
klasörü ya da ortak şemada JSON) karşılaştırılır. Eşleşme: IoU ≥ 0,5, bire bir.
Tutarlılık = 2·eşleşen / (n₁ + n₂); hedef ≥ 0,80.

Kullanım::

    python -m src.dataset.agreement_report --first data/annotations/annotations.json \\
        --repeat data/annotations/roboflow_repeat --images data/images \\
        --out data/metadata/agreement_report.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.dataset.annotation_utils import annotation_agreement, craters_to_pixels, load_records, pooled_agreement
from src.evaluation.metrics import crater_subgroups

TARGET = 0.80


def agreement_table(first: dict, repeat: dict, ids: list[str] | None = None, iou_threshold: float = 0.5) -> pd.DataFrame:
    ids = ids if ids is not None else sorted(repeat)
    rows = []
    for i in ids:
        if i not in first or i not in repeat:
            raise KeyError(f"{i}: iki etiket kümesinde de bulunmalı")
        a = annotation_agreement(first[i], repeat[i], iou_threshold)
        ref = craters_to_pixels(first[i])
        small = crater_subgroups(ref)["small"] if len(ref) else np.zeros(0, bool)
        unmatched_small = int(small[list(a["unmatched_first"])].sum()) if len(a["unmatched_first"]) else 0
        rows.append({
            "image_id": i, "n_first": a["n_first"], "n_repeat": a["n_second"], "matched": a["matched"],
            "agreement": a["agreement"], "unmatched_first": len(a["unmatched_first"]),
            "unmatched_repeat": len(a["unmatched_second"]), "unmatched_first_small": unmatched_small,
        })
    return pd.DataFrame(rows)


def pooled(df: pd.DataFrame) -> float:
    return pooled_agreement([{"n_first": r.n_first, "n_second": r.n_repeat, "matched": r.matched} for r in df.itertuples()])


def main(argv=None) -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser(description="Kör tekrar tutarlılığı (D12)")
    ap.add_argument("--first", type=Path, default=Path("data/annotations/annotations.json"))
    ap.add_argument("--repeat", type=Path, required=True, help="YOLO klasörü ya da JSON")
    ap.add_argument("--images", type=Path, default=Path("data/images"))
    ap.add_argument("--ids", type=Path, default=Path("data/metadata/blind_repeat_ids.txt"))
    ap.add_argument("--out", type=Path, default=Path("data/metadata/agreement_report.csv"))
    args = ap.parse_args(argv)
    first = load_records(args.first)
    if args.repeat.is_dir() and any(args.repeat.glob("*.json")):  # LabelMe klasörü
        import json

        from src.dataset.annotation_utils import from_labelme
        repeat = {}
        for f in sorted(args.repeat.glob("*.json")):
            rec = from_labelme(json.loads(f.read_text(encoding="utf-8")), image_id=f.stem)
            keep = [(x, y, r) for x, y, r in craters_to_pixels(rec) if 2 * r >= 8.0]
            from src.dataset.annotation_utils import build_geometry_record
            repeat[f.stem] = build_geometry_record(f.stem, rec["width"], rec["height"], keep, "oracle")
    elif args.repeat.is_dir():
        from src.dataset.import_yolo import yolo_dir_to_records
        repeat = {r["image_id"]: r for r in yolo_dir_to_records(args.repeat, args.images, min_diameter=8.0)}
    else:
        repeat = load_records(args.repeat)
    ids = [l.strip() for l in args.ids.read_text(encoding="utf-8").splitlines() if l.strip()] if args.ids.exists() else None
    missing = [i for i in (ids or []) if i not in repeat]
    if missing:
        sys.exit(f"Tekrar etiketi eksik görüntüler ({len(missing)}): {', '.join(missing[:5])}...")
    df = agreement_table(first, repeat, ids)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    p = pooled(df)
    print(f"\nHavuzlanmış tutarlılık: {p:.3f} (hedef ≥ {TARGET:.2f}) -> {'GEÇTİ' if p >= TARGET else 'HEDEFİN ALTINDA'}")
    print(f"Görüntü ortalaması: {df.agreement.mean():.3f}; ilk etikette olup tekrarda bulunmayan: {df.unmatched_first.sum()} "
          f"(bunların {df.unmatched_first_small.sum()}'i küçük krater); tekrarda yeni: {df.unmatched_repeat.sum()}")
    print(f"-> {args.out}")


if __name__ == "__main__":  # pragma: no cover
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
