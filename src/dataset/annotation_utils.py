"""Etiket dönüşümü ve ortak veri sözleşmesi şema doğrulaması (D14, D12).

Ortak geometri kaydı (PROJECT_PLAN §7, v1)::

    {"image_id": "lunar_0001", "width": 1024, "height": 1024,
     "geometry_source": "oracle", "crater_count": 1,
     "craters": [{"id": 1, "x": 0.25, "y": 0.42, "r": 0.08,
                  "edge_confidence": null, "nearest_neighbor_distance_px": null}]}

Orijin sol üst; ``x = x_px / width``, ``y = y_px / height``, ``r = r_px / width``.
Geometrik hesaplar her zaman piksel uzayında yapılır.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

SCHEMA_VERSION = "1.0"
GEOMETRY_SOURCES = ("oracle", "hough", "corrupted")
CRATER_REQUIRED = ("id", "x", "y", "r")
CRATER_OPTIONAL = ("edge_confidence", "nearest_neighbor_distance_px")


class SchemaError(ValueError):
    """Geometri kaydı ortak sözleşmeye uymuyor."""


# ---------------------------------------------------------------------------
# Koordinat dönüşümleri
# ---------------------------------------------------------------------------

def normalize_crater(x_px: float, y_px: float, r_px: float, width: int, height: int) -> tuple[float, float, float]:
    """Piksel → normalize (x/width, y/height, r/width)."""
    return x_px / width, y_px / height, r_px / width


def denormalize_crater(x: float, y: float, r: float, width: int, height: int) -> tuple[float, float, float]:
    """Normalize → piksel."""
    return x * width, y * height, r * width


def craters_to_pixels(record: Mapping[str, Any]) -> np.ndarray:
    """Geometri kaydındaki kraterleri (N,3) piksel dizisine çevirir."""
    w, h = record["width"], record["height"]
    rows = [denormalize_crater(c["x"], c["y"], c["r"], w, h) for c in record.get("craters", [])]
    return np.asarray(rows, dtype=float).reshape(-1, 3)


def points_to_pixels(points: Iterable[Mapping[str, float]], width: int, height: int) -> np.ndarray:
    """Normalize ``{"x","y"}`` noktalarını (N,2) piksel dizisine çevirir."""
    rows = [(p["x"] * width, p["y"] * height) for p in points]
    return np.asarray(rows, dtype=float).reshape(-1, 2)


# ---------------------------------------------------------------------------
# Kayıt üretimi ve doğrulama
# ---------------------------------------------------------------------------

def build_geometry_record(
    image_id: str,
    width: int,
    height: int,
    craters_px: Iterable[Iterable[float]],
    geometry_source: str = "oracle",
    extra_fields: Iterable[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Piksel dairelerinden (x, y, r) ortak sözleşmeye uygun kayıt üretir.

    Bilinmeyen opsiyonel alanlar ``None`` (JSON'da ``null``) olarak yazılır;
    değer uydurulmaz. ``extra_fields`` verilirse krater sırasıyla eşleşmelidir.
    """
    circles = [tuple(float(v) for v in c) for c in craters_px]
    extras = list(extra_fields) if extra_fields is not None else [{}] * len(circles)
    if len(extras) != len(circles):
        raise ValueError("extra_fields uzunluğu krater sayısına eşit olmalı.")
    craters = []
    for i, ((x, y, r), extra) in enumerate(zip(circles, extras), start=1):
        nx, ny, nr = normalize_crater(x, y, r, width, height)
        crater = {"id": i, "x": nx, "y": ny, "r": nr}
        for key in CRATER_OPTIONAL:
            crater[key] = extra.get(key)
        craters.append(crater)
    record = {
        "image_id": image_id,
        "width": int(width),
        "height": int(height),
        "geometry_source": geometry_source,
        "crater_count": len(craters),
        "craters": craters,
    }
    validate_geometry_record(record)
    return record


def geometry_record_errors(record: Mapping[str, Any]) -> list[str]:
    """Kayıttaki tüm şema hatalarını liste olarak döndürür (boş liste = geçerli)."""
    errs: list[str] = []
    for key in ("image_id", "width", "height", "geometry_source", "crater_count", "craters"):
        if key not in record:
            errs.append(f"eksik alan: {key}")
    if errs:
        return errs

    if not isinstance(record["image_id"], str) or not record["image_id"]:
        errs.append("image_id boş olmayan metin olmalı")
    for key in ("width", "height"):
        v = record[key]
        if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
            errs.append(f"{key} pozitif tam sayı olmalı")
    if record["geometry_source"] not in GEOMETRY_SOURCES:
        errs.append(f"geometry_source {GEOMETRY_SOURCES} içinden olmalı, gelen: {record['geometry_source']!r}")
    craters = record["craters"]
    if not isinstance(craters, list):
        return errs + ["craters liste olmalı"]
    if record["crater_count"] != len(craters):
        errs.append(f"crater_count ({record['crater_count']}) krater sayısına ({len(craters)}) eşit değil")

    seen_ids: set[Any] = set()
    for idx, c in enumerate(craters):
        where = f"craters[{idx}]"
        if not isinstance(c, Mapping):
            errs.append(f"{where} nesne olmalı")
            continue
        for key in CRATER_REQUIRED:
            if key not in c:
                errs.append(f"{where}: eksik alan {key}")
        if any(k not in c for k in CRATER_REQUIRED):
            continue
        if c["id"] in seen_ids:
            errs.append(f"{where}: tekrar eden id {c['id']}")
        seen_ids.add(c["id"])
        for key in ("x", "y", "r"):
            v = c[key]
            if not _is_finite_number(v):
                errs.append(f"{where}.{key} sonlu sayı olmalı")
        if _is_finite_number(c["r"]) and c["r"] <= 0:
            errs.append(f"{where}.r pozitif olmalı")
        for key in ("x", "y"):
            if _is_finite_number(c[key]) and not (0.0 <= c[key] <= 1.0):
                errs.append(f"{where}.{key} merkez görüntü içinde olmalı (0–1)")
        for key in CRATER_OPTIONAL:
            v = c.get(key)
            if v is not None and not _is_finite_number(v):
                errs.append(f"{where}.{key} sayı veya null olmalı")
    return errs


def validate_geometry_record(record: Mapping[str, Any]) -> None:
    """Geçersiz kayıtta ``SchemaError`` fırlatır."""
    errs = geometry_record_errors(record)
    if errs:
        raise SchemaError(f"{record.get('image_id', '?')}: " + "; ".join(errs))


def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ---------------------------------------------------------------------------
# Etiketleme aracı dönüşümleri
# ---------------------------------------------------------------------------

def fit_circle(points: Iterable[Iterable[float]], width: int | None = None, height: int | None = None, border_tol: float = 1.0) -> tuple[float, float, float] | None:
    """Kenar noktalarına en küçük kareler (Kasa) daire uydurur.

    ``width``/``height`` verilirse görüntü sınırı üzerindeki noktalar (çerçeveyi
    izleyen noktalar, krater kenarı değil) atılır. 3'ten az nokta kalırsa veya
    noktalar doğrusal ise None döner.
    """
    p = np.asarray(list(points), dtype=float).reshape(-1, 2)
    if width is not None and height is not None:
        on_border = (p[:, 0] <= border_tol) | (p[:, 0] >= width - border_tol) | (p[:, 1] <= border_tol) | (p[:, 1] >= height - border_tol)
        p = p[~on_border]
    if len(p) < 3:
        return None
    a = np.column_stack([2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))])
    b = (p**2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    cx, cy, c = sol
    r2 = c + cx**2 + cy**2
    if not np.isfinite(r2) or r2 <= 0 or np.linalg.matrix_rank(a) < 3:
        return None
    return float(cx), float(cy), float(math.sqrt(r2))


def shape_to_circle(shape: Mapping[str, Any], width: int, height: int) -> tuple[float, float, float] | None:
    """LabelMe şeklini daireye çevirir: ``circle`` doğrudan, ``polygon`` daire uydurmayla."""
    pts = shape.get("points", [])
    if shape.get("shape_type") == "circle" and len(pts) >= 2:
        (cx, cy), (px, py) = pts[:2]
        r = math.hypot(px - cx, py - cy)
        return (float(cx), float(cy), float(r)) if r > 0 else None
    if shape.get("shape_type") == "polygon":
        return fit_circle(pts, width, height)
    return None


def from_labelme(
    data: Mapping[str, Any],
    image_id: str | None = None,
    label: str | None = "crater",
    allow_polygons: bool = True,
) -> dict[str, Any]:
    """LabelMe JSON → oracle geometri kaydı.

    LabelMe ``circle`` şekli iki nokta tutar: merkez ve çember üzerindeki bir nokta.
    Protokol daire ister; ``allow_polygons=True`` ise kenarı izleyen çokgenlere
    daire uydurulur (``fit_circle``). Merkezi görüntü dışında kalan uydurulmuş
    daireler protokol gereği alınmaz. ``label`` None ise tüm etiketler alınır.
    """
    width, height = int(data["imageWidth"]), int(data["imageHeight"])
    if image_id is None:
        image_id = Path(str(data.get("imagePath", "")).replace("\\", "/")).stem
    circles = []
    for shape in data.get("shapes", []):
        if label is not None and shape.get("label") != label:
            continue
        if shape.get("shape_type") == "polygon" and not allow_polygons:
            continue
        c = shape_to_circle(shape, width, height)
        if c is None:
            continue
        if 0 <= c[0] <= width and 0 <= c[1] <= height:
            circles.append(c)
    return build_geometry_record(image_id, width, height, circles, "oracle")


def from_cvat_xml(path: str | Path, label: str | None = "crater") -> list[dict[str, Any]]:
    """CVAT "for images 1.1" XML → oracle kayıt listesi.

    Daireler CVAT'te ``ellipse`` olarak etiketlenir; yarıçap ``(rx+ry)/2`` alınır.
    ``rx`` ve ``ry`` %10'dan fazla farklıysa ``ValueError`` fırlatılır (protokol
    gereği daire beklenir).
    """
    root = ET.parse(path).getroot()
    records = []
    for img in root.iter("image"):
        width, height = int(img.get("width")), int(img.get("height"))
        circles = []
        for el in img.iter("ellipse"):
            if label is not None and el.get("label") != label:
                continue
            cx, cy = float(el.get("cx")), float(el.get("cy"))
            rx, ry = float(el.get("rx")), float(el.get("ry"))
            if max(rx, ry) > 1.1 * min(rx, ry):
                raise ValueError(f"{img.get('name')}: daire değil (rx={rx}, ry={ry})")
            circles.append((cx, cy, (rx + ry) / 2))
        image_id = Path(img.get("name")).stem
        records.append(build_geometry_record(image_id, width, height, circles, "oracle"))
    return records


# ---------------------------------------------------------------------------
# Dosya giriş/çıkışı (annotations.json / oracle_geometry.json)
# ---------------------------------------------------------------------------

def save_records(records: Iterable[Mapping[str, Any]], path: str | Path, **meta: Any) -> None:
    """Kayıtları doğrulayıp sürüm bilgisiyle JSON'a yazar. Tekrarlanan image_id reddedilir."""
    records = list(records)
    ids = [r["image_id"] for r in records]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise SchemaError(f"Tekrarlanan image_id: {sorted(dup)}")
    for r in records:
        validate_geometry_record(r)
    payload = {"schema_version": SCHEMA_VERSION, **meta, "records": records}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_records(path: str | Path) -> dict[str, dict[str, Any]]:
    """JSON dosyasını okuyup doğrular; ``image_id → kayıt`` sözlüğü döndürür."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    records = payload["records"] if isinstance(payload, dict) else payload
    out: dict[str, dict[str, Any]] = {}
    for r in records:
        validate_geometry_record(r)
        if r["image_id"] in out:
            raise SchemaError(f"Tekrarlanan image_id: {r['image_id']}")
        out[r["image_id"]] = r
    return out


# ---------------------------------------------------------------------------
# Kör tekrar etiketleme tutarlılığı (D12)
# ---------------------------------------------------------------------------

def annotation_agreement(first: Mapping[str, Any], second: Mapping[str, Any], iou_threshold: float = 0.5) -> dict[str, Any]:
    """Aynı görüntünün iki etiketleme oturumu arasındaki eşleşme oranı.

    ``agreement`` = 2·eşleşen / (n1 + n2) (Dice/F1 biçimi, simetrik). İki oturum da
    boşsa 1,0 kabul edilir. Hedef: ≥ 0,80.
    """
    from src.evaluation.matching import match_iou

    if first["image_id"] != second["image_id"]:
        raise ValueError("Farklı görüntülerin etiketleri karşılaştırılamaz.")
    a, b = craters_to_pixels(first), craters_to_pixels(second)
    m = match_iou(a, b, iou_threshold)
    total = len(a) + len(b)
    return {
        "image_id": first["image_id"],
        "n_first": len(a),
        "n_second": len(b),
        "matched": m.tp,
        "agreement": 1.0 if total == 0 else 2 * m.tp / total,
        "unmatched_first": m.unmatched_pred,
        "unmatched_second": m.unmatched_ref,
    }


def pooled_agreement(results: Iterable[Mapping[str, Any]]) -> float:
    """Görüntü düzeyi sonuçlardan toplam (havuzlanmış) eşleşme oranı."""
    results = list(results)
    total = sum(r["n_first"] + r["n_second"] for r in results)
    matched = sum(r["matched"] for r in results)
    return 1.0 if total == 0 else 2 * matched / total


if __name__ == "__main__":  # pragma: no cover - küçük CLI
    import argparse

    ap = argparse.ArgumentParser(description="LabelMe/CVAT etiketlerini ortak JSON'a aktar (D14).")
    ap.add_argument("--labelme-dir", type=Path, help="LabelMe .json dosyalarının klasörü")
    ap.add_argument("--cvat-xml", type=Path, help="CVAT for images 1.1 XML dosyası")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--annotator-session", default="primary", help="örn. primary / blind_repeat")
    args = ap.parse_args()
    recs: list[dict[str, Any]] = []
    if args.labelme_dir:
        for f in sorted(args.labelme_dir.glob("*.json")):
            recs.append(from_labelme(json.loads(f.read_text(encoding="utf-8")), image_id=f.stem))
    if args.cvat_xml:
        recs.extend(from_cvat_xml(args.cvat_xml))
    save_records(recs, args.out, annotator_session=args.annotator_session)
    print(f"{len(recs)} kayıt yazıldı -> {args.out}")
