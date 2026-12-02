"""LabelMe etiketlerini COCO (bbox) formatına çevirir (Roboflow'a örnek yüklemek için).

Yalnızca otomatik denetimden geçen şekiller alınır: merkezi görüntü içinde,
çapı >= ``min_diameter`` ve daireye çevrilebilen. Daire -> kutu: [x-r, y-r, 2r, 2r]
(görüntü sınırına kırpılır).

Kullanım::

    python -m src.dataset.export_coco data/annotations/labelme_pilot --images data/pilot --out data/annotations/roboflow_examples
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from src.dataset.annotation_qc import MIN_DIAMETER_PX, read_circles

CATEGORIES = ("crater", "crater_uncertain")


def labelme_dir_to_coco(label_dir: Path, image_dir: Path, labels=("crater",), min_diameter: float = MIN_DIAMETER_PX) -> dict:
    images, anns = [], []
    cats = [{"id": i + 1, "name": n, "supercategory": "none"} for i, n in enumerate(labels)]
    cat_id = {c["name"]: c["id"] for c in cats}
    for img_id, f in enumerate(sorted(label_dir.glob("*.json")), start=1):
        data = json.loads(f.read_text(encoding="utf-8"))
        w, h = data["imageWidth"], data["imageHeight"]
        if not (image_dir / f"{f.stem}.png").exists():
            raise FileNotFoundError(image_dir / f"{f.stem}.png")
        images.append({"id": img_id, "file_name": f"{f.stem}.png", "width": w, "height": h})
        for c in read_circles(data).itertuples():
            if c.label not in cat_id or not (c.r > 0) or 2 * c.r < min_diameter:
                continue
            if not (0 <= c.x <= w and 0 <= c.y <= h):
                continue
            x0, y0 = max(0.0, c.x - c.r), max(0.0, c.y - c.r)
            x1, y1 = min(float(w), c.x + c.r), min(float(h), c.y + c.r)
            bw, bh = x1 - x0, y1 - y0
            anns.append({
                "id": len(anns) + 1, "image_id": img_id, "category_id": cat_id[c.label],
                "bbox": [round(x0, 2), round(y0, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2), "iscrowd": 0,
            })
    return {"images": images, "annotations": anns, "categories": cats}


def main(argv=None) -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser(description="LabelMe -> COCO (Roboflow yüklemesi)")
    ap.add_argument("label_dir", type=Path)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--include-uncertain", action="store_true")
    args = ap.parse_args(argv)
    labels = CATEGORIES if args.include_uncertain else ("crater",)
    coco = labelme_dir_to_coco(args.label_dir, args.images, labels)
    args.out.mkdir(parents=True, exist_ok=True)
    for im in coco["images"]:
        shutil.copy2(args.images / im["file_name"], args.out / im["file_name"])
    (args.out / "_annotations.coco.json").write_text(json.dumps(coco, indent=1), encoding="utf-8")
    print(f"{len(coco['images'])} görüntü, {len(coco['annotations'])} kutu -> {args.out}")


if __name__ == "__main__":  # pragma: no cover
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
