"""Orijinal görüntü ve aday kırpımları için tek B3 mozaiği (V17–V19)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np
from PIL import Image, ImageDraw

from src.dataset.annotation_utils import craters_to_pixels, validate_geometry_record
from src.vision.visual_marker import MARKER_COLOR, draw_circle_and_center


@dataclass(frozen=True)
class MosaicConfig:
    tile_size_px: int
    max_candidates: int
    crop_radius_multipliers: tuple[float, ...]

    def __post_init__(self) -> None:
        if type(self.tile_size_px) is not int or self.tile_size_px < 16:
            raise ValueError("Mozaik hücre boyutu en az 16 px olmalı.")
        if type(self.max_candidates) is not int or self.max_candidates < 1:
            raise ValueError("Mozaik için pozitif bir aday sınırı gerekli.")
        scales = self.crop_radius_multipliers
        if len(scales) < 2 or not np.isfinite(scales).all() or any(s <= 1 for s in scales):
            raise ValueError("En az iki sonlu ve 1'den büyük kırpım ölçeği gerekli.")
        if any(a >= b for a, b in zip(scales, scales[1:])):
            raise ValueError("Kırpım ölçekleri artan sırada olmalı.")


def tile_transform(
    source_box: tuple[float, float, float, float],
    mosaic_box: tuple[int, int, int, int],
    width: int,
    height: int,
) -> dict:
    """Yarı açık kutular arasında piksel kenarı koordinatları için çift yönlü afin dönüşüm."""
    x0, y0, x1, y1 = source_box
    left, top, right, bottom = mosaic_box
    sx = (right - left) / (x1 - x0)
    sy = (bottom - top) / (y1 - y0)
    tx, ty = left - x0 * sx, top - y0 * sy
    return {
        "source_box_xyxy": list(source_box),
        "visible_source_box_xyxy": [max(0, x0), max(0, y0), min(width, x1), min(height, y1)],
        "mosaic_box_xyxy": list(mosaic_box),
        "source_to_mosaic": [sx, 0, tx, 0, sy, ty],
        "mosaic_to_source": [1 / sx, 0, -tx / sx, 0, 1 / sy, -ty / sy],
    }


def build_mosaic(
    image: np.ndarray, record: Mapping[str, Any], config: MosaicConfig
) -> tuple[Image.Image, dict]:
    """Solda ham görüntüyü, sağda her aday için bir ölçek satırını yerleştirir."""
    validate_geometry_record(record)
    width, height = record["width"], record["height"]
    if image.shape[:2] != (height, width):
        raise ValueError("Geometri boyutları kaynak görüntüyle uyuşmuyor.")
    raw = Image.fromarray(image).convert("RGB")
    cell = config.tile_size_px
    left_width = 2 * cell
    canvas = Image.new(
        "RGB", (left_width + len(config.crop_radius_multipliers) * cell, config.max_candidates * cell)
    )
    raw_ratio = min(left_width / width, canvas.height / height)
    raw_size = (max(1, round(width * raw_ratio)), max(1, round(height * raw_ratio)))
    left = (left_width - raw_size[0]) // 2
    top = (canvas.height - raw_size[1]) // 2
    canvas.paste(raw.resize(raw_size, Image.Resampling.BICUBIC), (left, top))
    overview = tile_transform(
        (0, 0, width, height), (left, top, left + raw_size[0], top + raw_size[1]), width, height
    )
    circles = craters_to_pixels(record)
    order = np.argsort(-circles[:, 2], kind="stable")[:config.max_candidates]
    crops = []
    for row, index in enumerate(order):
        crater_id = record["craters"][index]["id"]
        x, y, radius = circles[index]
        x, y = x + 0.5, y + 0.5
        for column, scale in enumerate(config.crop_radius_multipliers):
            half_side = max(1.0, float(scale * radius))
            source_box = (x - half_side, y - half_side, x + half_side, y + half_side)
            tile = raw.transform(
                (cell, cell), Image.Transform.EXTENT, source_box,
                Image.Resampling.BICUBIC, fillcolor=(0, 0, 0),
            )
            draw = ImageDraw.Draw(tile)
            draw_circle_and_center(draw, (cell - 1) / 2, (cell - 1) / 2, radius * cell / (2 * half_side))
            draw.text((4, 4), str(crater_id), fill=MARKER_COLOR, stroke_width=1, stroke_fill="black")
            tx, ty = left_width + column * cell, row * cell
            canvas.paste(tile, (tx, ty))
            crops.append({
                "candidate_id": crater_id,
                "radius_multiplier": scale,
                **tile_transform(source_box, (tx, ty, tx + cell, ty + cell), width, height),
            })
    return canvas, {
        "image_id": record["image_id"],
        "geometry_source": record["geometry_source"],
        "source_size_px": [width, height],
        "mosaic_size_px": list(canvas.size),
        "coordinate_convention": "pixel edges; boxes are half-open; add 0.5 to geometry x/y for pixel edges",
        "candidate_count": record["crater_count"],
        "displayed_candidate_count": len(order),
        "settings": asdict(config),
        "overview": overview,
        "crops": crops,
    }
