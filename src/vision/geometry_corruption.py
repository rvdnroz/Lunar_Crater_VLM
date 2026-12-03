"""Oracle geometrisinden yeniden üretilebilir konum ve boyut bozulması."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from src.dataset.annotation_utils import build_geometry_record, craters_to_pixels, validate_geometry_record


@dataclass(frozen=True)
class CorruptionConfig:
    seed: int
    displacement_radius_range: tuple[float, float]
    radius_scale_range: tuple[float, float]

    def __post_init__(self) -> None:
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Tohum negatif olmayan bir tam sayı olmalı.")
        displacement_min, displacement_max = self.displacement_radius_range
        scale_min, scale_max = self.radius_scale_range
        if not np.isfinite((displacement_min, displacement_max, scale_min, scale_max)).all():
            raise ValueError("Bozulma sınırları sonlu olmalı.")
        if not 0 <= displacement_min <= displacement_max or not 0 < scale_min <= scale_max:
            raise ValueError("Bozulma aralıkları geçersiz.")


def corrupt_geometry(oracle: Mapping[str, Any], config: CorruptionConfig) -> dict:
    """Her çemberi piksel uzayında kaydırır, ölçekler ve merkezi görüntüye kırpar."""
    validate_geometry_record(oracle)
    if oracle["geometry_source"] != "oracle":
        raise ValueError("Bozulma girdisi oracle geometri olmalı.")
    image_id = oracle["image_id"]
    width, height = oracle["width"], oracle["height"]
    # Her görüntü kendi rastgele akışını kullanır ve toplu iş sırasından bağımsızdır.
    digest = hashlib.sha256(image_id.encode("utf-8")).digest()
    sequence = np.random.SeedSequence([config.seed, int.from_bytes(digest, "big")])
    rng = np.random.Generator(np.random.PCG64(sequence))
    circles = craters_to_pixels(oracle)
    count = len(circles)
    angles = rng.uniform(0, 2 * np.pi, count)
    shifts = circles[:, 2] * rng.uniform(*config.displacement_radius_range, size=count)
    circles[:, 0] = np.clip(circles[:, 0] + shifts * np.cos(angles), 0, width - 1)
    circles[:, 1] = np.clip(circles[:, 1] + shifts * np.sin(angles), 0, height - 1)
    circles[:, 2] *= rng.uniform(*config.radius_scale_range, size=count)
    record = build_geometry_record(image_id, width, height, circles, "corrupted")
    for crater, original in zip(record["craters"], oracle["craters"]):
        crater["id"] = original["id"]
    validate_geometry_record(record)
    return record
