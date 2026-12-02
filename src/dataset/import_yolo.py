"""Roboflow YOLO (txt) çıktısını geometri kayıtlarına çevirir ve ham/incelenmiş karşılaştırması yapar.

Kutu -> daire:
* Kenara değmeyen kutu: merkez = kutu merkezi, r = (w + h) / 4.
* Görüntü kenarına değen kutu kırpılmıştır: çap = uzun kenar, merkez kırpılan
  kenardan uzağa kaydırılır. Merkez görüntü dışına düşerse (kraterin yarısından
  azı görünüyor) daire alınmaz (protokol kuralı).

Kullanım::

    python -m src.dataset.import_yolo data/annotations/roboflow/auto_raw --images data/images --out data/annotations/auto_raw.json
    python -m src.dataset.import_yolo data/annotations/roboflow/reviewed --images data/images --compare data/annotations/roboflow/auto_raw
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.dataset.annotation_utils import annotation_agreement, build_geometry_record, save_records
from src.dataset.loader import image_size

BORDER_TOL = 1.0


def box_to_circle(x0: float, y0: float, x1: float, y1: float, width: int, height: int, tol: float = BORDER_TOL):
    """Piksel kutusu -> (x, y, r); merkez görüntü dışında kalırsa None."""
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return None
    left, top = x0 <= tol, y0 <= tol
    right, bottom = x1 >= width - tol, y1 >= height - tol
    if not (left or right or top or bottom):
        return ((x0 + x1) / 2, (y0 + y1) / 2, (w + h) / 4)
    d = max(w, h)
    r = d / 2
    cx = x1 - r if left and not right else (x0 + r if right and not left else (x0 + x1) / 2)
    cy = y1 - r if top and not bottom else (y0 + r if bottom and not top else (y0 + y1) / 2)
    if not (0 <= cx <= width and 0 <= cy <= height):
        return None
    return (cx, cy, r)


def read_yolo_file(path: Path, width: int, height: int, class_names: list[str], keep=("crater",)) -> list[tuple[float, float, float]]:
    rows = np.loadtxt(path, ndmin=2) if path.stat().st_size else np.empty((0, 5))
    out = []
    for row in rows:
        cls = class_names[int(row[0])]
        if cls not in keep:
            continue
        xc, yc, w, h = row[1] * width, row[2] * height, row[3] * width, row[4] * height
        c = box_to_circle(xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2, width, height)
        if c is not None:
            out.append(c)
    return out


def yolo_dir_to_records(label_dir: Path, image_dir: Path, keep=("crater",), min_diameter: float = 0.0) -> list[dict]:
    names_file = label_dir / "classes.txt"
    class_names = names_file.read_text(encoding="utf-8").split() if names_file.exists() else ["crater"]
    recs = []
    for f in sorted(label_dir.glob("*.txt")):
        if f.name == "classes.txt":
            continue
        image_id = f.stem.split(".rf.")[0].removesuffix("_png")
        w, h = image_size(image_dir / f"{image_id}.png")
        circles = [c for c in read_yolo_file(f, w, h, class_names, keep) if 2 * c[2] >= min_diameter]
        recs.append(build_geometry_record(image_id, w, h, circles, "oracle"))
    return recs


def compare(raw: list[dict], reviewed: list[dict]) -> pd.DataFrame:
    """Ham model çıktısı ile insan incelemesi: eşleşen, silinen, eklenen."""
    raw_by = {r["image_id"]: r for r in raw}
    rows = []
    for rev in reviewed:
        r = raw_by.get(rev["image_id"])
        if r is None:
            continue
        a = annotation_agreement(r, rev)
        n_raw, n_rev, m = r["crater_count"], rev["crater_count"], a["matched"]
        rows.append({"image_id": rev["image_id"], "n_model": n_raw, "n_reviewed": n_rev, "kept": m,
                     "deleted": n_raw - m, "added": n_rev - m,
                     "model_recall": m / n_rev if n_rev else np.nan,
                     "model_precision": m / n_raw if n_raw else np.nan})
    return pd.DataFrame(rows)


def main(argv=None) -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser(description="Roboflow YOLO -> geometri kayıtları")
    ap.add_argument("label_dir", type=Path)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--min-diameter", type=float, default=8.0)
    ap.add_argument("--compare", type=Path, help="Ham model çıktısı klasörü (label_dir = incelenmiş)")
    args = ap.parse_args(argv)
    recs = yolo_dir_to_records(args.label_dir, args.images, min_diameter=args.min_diameter)
    print(f"{len(recs)} görüntü, {sum(r['crater_count'] for r in recs)} krater")
    if args.out:
        save_records(recs, args.out, annotator_session="roboflow")
        print(f"-> {args.out}")
    if args.compare:
        raw = yolo_dir_to_records(args.compare, args.images, min_diameter=args.min_diameter)
        df = compare(raw, recs)
        pd.set_option("display.width", 200)
        print(df.round(2).to_string(index=False))
        tot = df[["n_model", "n_reviewed", "kept", "deleted", "added"]].sum()
        print(f"\nToplam: model {tot.n_model}, incelenmiş {tot.n_reviewed}, korunan {tot.kept}, "
              f"silinen {tot.deleted}, eklenen {tot.added}")
        print(f"Model recall {tot.kept / tot.n_reviewed:.2f}, precision {tot.kept / tot.n_model:.2f}")


if __name__ == "__main__":  # pragma: no cover
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
