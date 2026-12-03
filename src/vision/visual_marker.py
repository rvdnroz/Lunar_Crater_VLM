"""Orijinal çözünürlükte çember, merkez ve aday kimliği işaretleme."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from PIL import Image, ImageDraw

from src.dataset.annotation_utils import craters_to_pixels, validate_geometry_record

MARKER_COLOR = (0, 235, 255)


def draw_circle_and_center(draw: ImageDraw.ImageDraw, x: float, y: float, radius: float) -> None:
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=MARKER_COLOR)
    draw.line((x - 2, y, x + 2, y), fill=MARKER_COLOR)
    draw.line((x, y - 2, x, y + 2), fill=MARKER_COLOR)


def mark_geometry(image: np.ndarray, record: Mapping[str, Any]) -> Image.Image:
    """Orijinal görüntüyü değiştirmeden RGB işaretli bir kopya döndürür."""
    validate_geometry_record(record)
    width, height = record["width"], record["height"]
    if image.shape[:2] != (height, width):
        raise ValueError("Geometri boyutları kaynak görüntüyle uyuşmuyor.")
    marked = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(marked)
    circles = craters_to_pixels(record)
    for x, y, radius in circles:
        draw_circle_and_center(draw, x, y, radius)
    for crater, (x, y, radius) in zip(record["craters"], circles):
        label = str(crater["id"])
        left, top, right, bottom = draw.textbbox((0, 0), label, stroke_width=1)
        tx = max(-left, min(x + radius + 2, width - right))
        ty = max(-top, min(y - radius, height - bottom))
        draw.text((tx, ty), label, fill=MARKER_COLOR, stroke_width=1, stroke_fill="black")
    return marked
