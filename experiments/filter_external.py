"""Hazır YOLO krater verilerini eler ve gözle kontrol için kutulu önizleme sayfaları üretir.

Otomatik eleme: etiketi olmayan, okunamayan, birebir kopya ve düz (kontrastsız) görüntüler;
görüntü büyüklüğüne göre 224 px'lik hedefte 8 px altında kalan kutular.
Çıktı: onizleme/<veri>/sayfa_XXX.jpg (her kutucukta numara) ve onizleme/<veri>.csv.
Elle eleme: kötü numaralar onizleme/silinecekler.txt dosyasına "veri numara" biçiminde yazılır.
"""

import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1] / "data" / "ek_veri"
OUT = ROOT / "onizleme"
CELL, COLS, ROWS = 360, 5, 4


def label_path(image: Path) -> Path:
    parts = ["labels" if p == "images" else p for p in image.parts]
    return Path(*parts).with_suffix(".txt")


def main() -> None:
    seen: set[str] = set()
    OUT.mkdir(exist_ok=True)
    for ds in sorted((ROOT / "hazir_veri").iterdir()):
        rows, dropped = [], {"etiketsiz": 0, "bozuk": 0, "kopya": 0, "duz": 0}
        for img in sorted(ds.rglob("*.jpg")):
            lab = label_path(img)
            if not lab.exists():
                dropped["etiketsiz"] += 1
                continue
            try:
                im = Image.open(img).convert("RGB")
                boxes = [[float(v) for v in s.split()[1:5]] for s in lab.read_text().splitlines() if s.strip()]
            except (OSError, ValueError):
                dropped["bozuk"] += 1
                continue
            digest = hashlib.sha1(im.tobytes()).hexdigest()
            if digest in seen:
                dropped["kopya"] += 1
                continue
            seen.add(digest)
            if np.asarray(im.convert("L")).std() < 5:
                dropped["duz"] += 1
                continue
            big = [b for b in boxes if max(b[2], b[3]) * 224 >= 8]
            if not big:
                dropped["etiketsiz"] += 1
                continue
            rows.append((img, im.size, big, len(boxes) - len(big)))

        page_dir = OUT / ds.name
        page_dir.mkdir(exist_ok=True)
        per = COLS * ROWS
        for page in range((len(rows) + per - 1) // per):
            sheet = Image.new("RGB", (COLS * CELL, ROWS * CELL), "black")
            for k, (img, _, boxes, _) in enumerate(rows[page * per:(page + 1) * per]):
                tile = Image.open(img).convert("RGB").resize((CELL, CELL))
                draw = ImageDraw.Draw(tile)
                for x, y, w, h in boxes:
                    draw.ellipse([(x - w / 2) * CELL, (y - h / 2) * CELL, (x + w / 2) * CELL, (y + h / 2) * CELL],
                                 outline=(0, 255, 0))
                draw.rectangle([0, 0, 44, 13], fill="black")
                draw.text((3, 1), str(page * per + k), fill="yellow")
                draw.rectangle([0, 0, CELL - 1, CELL - 1], outline="white")
                sheet.paste(tile, ((k % COLS) * CELL, (k // COLS) * CELL))
            sheet.save(page_dir / f"sayfa_{page:03d}.jpg", quality=85)

        with open(OUT / f"{ds.name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["no", "gorsel", "genislik", "yukseklik", "kutu", "atilan_kucuk_kutu"])
            for i, (img, size, boxes, small) in enumerate(rows):
                w.writerow([i, img.relative_to(ROOT), *size, len(boxes), small])
        n_boxes = [len(r[2]) for r in rows] or [0]
        print(f"{ds.name}: kalan {len(rows)} görüntü, {sum(n_boxes)} kutu (ortanca {int(np.median(n_boxes))}), "
              f"atılan küçük kutu {sum(r[3] for r in rows)}, elenen {dropped}, boyutlar {sorted({r[1] for r in rows})[:4]}")
    marks = OUT / "silinecekler.txt"
    if not marks.exists():
        marks.write_text("# her satıra: veri numara   (örnek: robbins 37)\n")


if __name__ == "__main__":
    main()
