"""VLM koşulları için görüntü ve metin; K1 için doğrudan geometrik çıktı."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from PIL import Image

from src.dataset.annotation_utils import validate_geometry_record
from src.evaluation.metrics import SIZE_REF_TOP_K
from src.vision.geometry_generator import geometry_text
from src.vision.multiscale_crop import MosaicConfig, build_mosaic
from src.vision.visual_marker import mark_geometry


@dataclass
class ConditionInput:
    image: Image.Image | None
    geometry_text: str | None = None
    mosaic_transforms: dict | None = None


def build_condition_input(
    condition: str,
    image: np.ndarray | None,
    geometry: Mapping[str, Any] | None = None,
    mosaic_config: MosaicConfig | None = None,
    geometry_decimals: int | None = None,
) -> ConditionInput:
    """B0, B1, B2, B3, B3-T ve K2 için tek RGB görüntü (varsa) ve geometri metni üretir."""
    if condition == "B0":
        if image is None:
            raise ValueError("B0 koşulu için ham görüntü gereklidir.")
        if geometry is not None:
            raise ValueError("B0 koşulu geometrik kanıt kabul etmez.")
        return ConditionInput(Image.fromarray(image).convert("RGB"), None)

    if geometry is None:
        raise ValueError(f"{condition} koşulu için geometri kaydı gereklidir.")
    validate_geometry_record(geometry)

    if condition == "K2":
        return ConditionInput(None, geometry_text(geometry, geometry_decimals))

    if image is None:
        raise ValueError(f"{condition} koşulu için kaynak görüntü gereklidir.")
    if image.shape[:2] != (geometry["height"], geometry["width"]):
        raise ValueError("Geometri boyutları kaynak görüntüyle uyuşmuyor.")
    if condition == "B1":
        return ConditionInput(mark_geometry(image, geometry))
    if condition == "B2":
        return ConditionInput(Image.fromarray(image).convert("RGB"), geometry_text(geometry, geometry_decimals))
    if condition == "B3":
        if mosaic_config is None:
            raise ValueError("B3 için mozaik ayarları gerekli.")
        mosaic, transforms = build_mosaic(image, geometry, mosaic_config)
        return ConditionInput(mosaic, geometry_text(geometry, geometry_decimals), transforms)
    if condition == "B3-T":
        if geometry["geometry_source"] != "hough":
            raise ValueError("B3-T yalnız Hough geometrisiyle çalışır.")
        return ConditionInput(mark_geometry(image, geometry), geometry_text(geometry, geometry_decimals))
    raise ValueError(f"Desteklenmeyen görsel koşul: {condition}")


def build_k1_outputs(hough: Mapping[str, Any]) -> dict:
    """Sabit soru şemalarında sayım, konum ve en büyük üç kraterin boyutunu döndürür."""
    validate_geometry_record(hough)
    if hough["geometry_source"] != "hough":
        raise ValueError("K1 için Hough geometrisi gerekli.")
    craters = [{key: crater[key] for key in ("x", "y", "r")} for crater in hough["craters"]]
    largest = sorted(craters, key=lambda crater: -crater["r"])[:SIZE_REF_TOP_K]
    return {
        "image_id": hough["image_id"],
        "condition": "K1",
        "geometry_source": "hough",
        "count": {"sayi": len(craters)},
        "location": {"craters": craters},
        "size": {"craters": largest},
    }
