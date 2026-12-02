"""Etiket kalite kontrolü ve görsel inceleme (D09–D12).

* ``qc_labelme``: protokol kurallarının otomatik denetimi (boyut, sınır,
  mükerrer daire, etiket adı, şekil türü). Nihai etiketlerde yalnızca bu
  otomatik denetim kullanılır.
* ``render_overlay``: etiketleri büyütülmüş görüntü üzerine numaralı daireler
  olarak çizer (pilotta protokol geri bildirimi için).

Kullanım::

    python -m src.dataset.annotation_qc data/annotations/labelme_pilot --images data/pilot --overlay results/figures/pilot_overlay
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.dataset.annotation_utils import shape_to_circle
from src.evaluation.circle_iou import pairwise_iou

VALID_LABELS = ("crater", "crater_uncertain")
MIN_DIAMETER_PX = 8.0
DUPLICATE_IOU = 0.7


def read_circles(data: dict[str, Any]) -> pd.DataFrame:
    """LabelMe JSON'daki tüm şekilleri tablo olarak döndürür (sıra numarası = ``idx``).

    Çokgenlere daire uydurulur (``shape_to_circle``); uydurulamazsa x/y/r NaN kalır.
    """
    rows = []
    w, h = data["imageWidth"], data["imageHeight"]
    for idx, s in enumerate(data.get("shapes", []), start=1):
        row = {"idx": idx, "label": s.get("label"), "shape_type": s.get("shape_type"), "x": np.nan, "y": np.nan, "r": np.nan}
        c = shape_to_circle(s, w, h)
        if c is not None:
            row.update(x=c[0], y=c[1], r=c[2])
        rows.append(row)
    return pd.DataFrame(rows, columns=["idx", "label", "shape_type", "x", "y", "r"])


def qc_labelme(data: dict[str, Any], min_diameter: float = MIN_DIAMETER_PX) -> list[dict[str, Any]]:
    """Protokol ihlallerini listeler. Her sorun: idx, kod, açıklama."""
    w, h = data["imageWidth"], data["imageHeight"]
    df = read_circles(data)
    issues = []

    def add(idx, code, msg):
        issues.append({"idx": idx, "code": code, "message": msg})

    for r in df.itertuples():
        if r.shape_type == "polygon" and not np.isnan(r.r):
            add(r.idx, "polygon_fitted", "çokgen; daire uyduruldu (protokol: daire aracı)")
        elif r.shape_type != "circle" or np.isnan(r.r):
            add(r.idx, "not_circle", f"şekil türü '{r.shape_type}' daireye çevrilemedi")
            continue
        if r.label not in VALID_LABELS:
            add(r.idx, "bad_label", f"etiket '{r.label}' ({'/'.join(VALID_LABELS)} olmalı)")
        if r.r <= 0:
            add(r.idx, "zero_radius", "yarıçap 0")
            continue
        if 2 * r.r < min_diameter:
            add(r.idx, "too_small", f"çap {2 * r.r:.1f} px < {min_diameter:g} px")
        if not (0 <= r.x <= w and 0 <= r.y <= h):
            add(r.idx, "center_outside", f"merkez görüntü dışında ({r.x:.1f}, {r.y:.1f})")
        else:
            # Görünen çevre oranı (görüntü içindeki çember noktaları)
            t = np.linspace(0, 2 * np.pi, 360, endpoint=False)
            xs, ys = r.x + r.r * np.cos(t), r.y + r.r * np.sin(t)
            vis = np.mean((xs >= 0) & (xs <= w) & (ys >= 0) & (ys <= h))
            if vis < 0.5:
                add(r.idx, "rim_mostly_outside", f"çevrenin yalnızca %{vis * 100:.0f}'i görüntü içinde")

    circ = df[df.r > 0]
    if len(circ) > 1:
        iou = pairwise_iou(circ[["x", "y", "r"]].to_numpy(), circ[["x", "y", "r"]].to_numpy())
        np.fill_diagonal(iou, 0)
        ids = circ.idx.to_numpy()
        for i, j in zip(*np.where(np.triu(iou) >= DUPLICATE_IOU)):
            add(int(ids[i]), "duplicate", f"#{ids[j]} ile IoU {iou[i, j]:.2f} (mükerrer olabilir)")
    return issues


def _font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_overlay(image_path: Path, data: dict[str, Any], out_path: Path, scale: int = 4, enhance: bool = True) -> Path:
    """Etiketleri ``scale`` kat büyütülmüş görüntüye numaralı çizer.

    Yeşil = crater, sarı = crater_uncertain, kırmızı = kural ihlali olan şekil,
    mavi ince çizgi = çizilen çokgen (daire ondan uyduruldu).
    Sol: yalnızca görüntü; sağ: etiketli görüntü.
    """
    img = Image.open(image_path).convert("L")
    if enhance:
        img = ImageOps.autocontrast(img, cutoff=1)
    big = img.resize((img.width * scale, img.height * scale), Image.LANCZOS).convert("RGB")
    over = big.copy()
    d = ImageDraw.Draw(over)
    font = _font(max(10, 3 * scale))
    bad = {i["idx"] for i in qc_labelme(data) if i["code"] != "polygon_fitted"}
    for s in data.get("shapes", []):
        if s.get("shape_type") == "polygon":
            d.line([(x * scale, y * scale) for x, y in s["points"] + s["points"][:1]], fill=(0, 200, 255), width=1)
    for r in read_circles(data).itertuples():
        if np.isnan(r.r):
            continue
        color = (255, 60, 60) if r.idx in bad else ((255, 220, 0) if r.label == "crater_uncertain" else (60, 255, 60))
        x, y, rr = r.x * scale, r.y * scale, r.r * scale
        d.ellipse([x - rr, y - rr, x + rr, y + rr], outline=color, width=2)
        d.text((x + rr * 0.7 + 2, y - rr * 0.7 - 4 * scale), str(r.idx), fill=color, font=font)
    canvas = Image.new("RGB", (big.width * 2 + 10, big.height), (255, 255, 255))
    canvas.paste(big, (0, 0))
    canvas.paste(over, (big.width + 10, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def summarize_dir(label_dir: Path, image_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Klasördeki tüm LabelMe dosyaları için (görüntü özeti, sorun listesi)."""
    summary, all_issues = [], []
    expected = {p.stem for p in image_dir.glob("*.png")} if image_dir else set()
    for f in sorted(label_dir.glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        df = read_circles(data)
        circ = df[df.r > 0]
        issues = qc_labelme(data)
        summary.append({
            "image_id": f.stem,
            "n_crater": int((circ.label == "crater").sum()),
            "n_uncertain": int((circ.label == "crater_uncertain").sum()),
            "n_polygon": int((df.shape_type == "polygon").sum()),
            "n_unusable": int(len(df) - len(circ) + (~circ.label.isin(VALID_LABELS)).sum()),
            "diam_min": float(2 * circ.r.min()) if len(circ) else np.nan,
            "diam_median": float(2 * circ.r.median()) if len(circ) else np.nan,
            "diam_max": float(2 * circ.r.max()) if len(circ) else np.nan,
            "n_issues": len(issues),
        })
        all_issues += [{"image_id": f.stem, **i} for i in issues]
    for missing in sorted(expected - {s["image_id"] for s in summary}):
        summary.append({"image_id": missing, "n_issues": 1})
        all_issues.append({"image_id": missing, "idx": None, "code": "missing_file", "message": "etiket dosyası yok"})
    return pd.DataFrame(summary), pd.DataFrame(all_issues, columns=["image_id", "idx", "code", "message"])


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser(description="LabelMe etiket kalite kontrolü")
    ap.add_argument("label_dir", type=Path)
    ap.add_argument("--images", type=Path, help="Görüntü klasörü (eksik dosya kontrolü ve overlay için)")
    ap.add_argument("--overlay", type=Path, help="Overlay görsellerinin yazılacağı klasör")
    args = ap.parse_args(argv)
    summary, issues = summarize_dir(args.label_dir, args.images)
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False))
    print("\nSorunlar:" if len(issues) else "\nSorun yok.")
    if len(issues):
        print(issues.to_string(index=False))
    if args.overlay and args.images:
        for f in sorted(args.label_dir.glob("*.json")):
            data = json.loads(f.read_text(encoding="utf-8"))
            render_overlay(args.images / f"{f.stem}.png", data, args.overlay / f"{f.stem}.png")
        print(f"\nOverlay -> {args.overlay}")


if __name__ == "__main__":  # pragma: no cover
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
