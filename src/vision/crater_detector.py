"""Hough çember adayları ve piksel uzayında aday ölçümleri (V06–V09)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.dataset.annotation_utils import build_geometry_record
from src.evaluation.circle_iou import circle_iou
from src.vision.preprocessing import PreprocessingConfig, preprocess_image


@dataclass(frozen=True)
class HoughConfig:
    dp: float
    min_distance_px: float
    min_radius_px: int
    max_radius_px: int
    edge_tolerance_px: float
    min_edge_confidence: float
    duplicate_iou: float
    gradient_threshold: float
    circle_quality: float

    def __post_init__(self) -> None:
        if not np.isfinite(list(vars(self).values())).all():
            raise ValueError("Hough ayarları sonlu olmalı.")
        if self.dp < 1 or min(self.min_distance_px, self.gradient_threshold) <= 0:
            raise ValueError("Hough çözünürlüğü, merkez uzaklığı veya gradyan eşiği geçersiz.")
        if not 1 <= self.min_radius_px <= self.max_radius_px:
            raise ValueError("Hough yarıçap aralığı geçersiz.")
        if self.edge_tolerance_px <= 0 or not 0 < self.min_edge_confidence <= 1:
            raise ValueError("Kenar desteği ayarları geçersiz.")
        if not 0 < self.duplicate_iou <= 1:
            raise ValueError("Yinelenen aday IoU eşiği (0, 1] aralığında olmalı.")
        if not 0 < self.circle_quality < 1:
            raise ValueError("Hough dairesellik eşiği (0, 1) aralığında olmalı.")


def edge_confidence(
    circles: np.ndarray, edges: np.ndarray, tolerance_px: float
) -> np.ndarray:
    """Görüntü içindeki çevre örneklerinin ne kadarının kenara yakın olduğunu ölçer."""
    distances = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5)
    height, width = edges.shape
    scores = np.zeros(len(circles), dtype=float)
    for i, (x, y, radius) in enumerate(circles):
        samples = max(16, int(np.ceil(2 * np.pi * radius)))
        angles = np.linspace(0, 2 * np.pi, samples, endpoint=False)
        xs = np.rint(x + radius * np.cos(angles)).astype(int)
        ys = np.rint(y + radius * np.sin(angles)).astype(int)
        visible = (0 <= xs) & (xs < width) & (0 <= ys) & (ys < height)
        if visible.any():
            scores[i] = np.mean(distances[ys[visible], xs[visible]] <= tolerance_px)
    return scores


def retain_candidates(circles: np.ndarray, scores: np.ndarray, config: HoughConfig) -> list[int]:
    """Benzer boyut ve konumdaki dairelerden kenar desteği güçlü olanı tutar."""
    order = sorted(range(len(circles)), key=lambda i: (-scores[i], *circles[i]))
    retained: list[int] = []
    for i in order:
        if scores[i] < config.min_edge_confidence:
            break
        if all(circle_iou(circles[i], circles[j]) < config.duplicate_iou for j in retained):
            retained.append(i)
    return retained


def detect_craters(
    image_id: str,
    denoised: np.ndarray,
    edges: np.ndarray,
    config: HoughConfig,
) -> dict:
    """Hough'u gri görüntüde çalıştırır ve filtrelenen adayları ortak şemada döndürür."""
    if denoised.ndim != 2 or denoised.dtype != np.uint8 or denoised.size == 0:
        raise ValueError("Hough girdisi boş olmayan 8 bit gri görüntü olmalı.")
    if edges.shape != denoised.shape or edges.dtype != np.uint8:
        raise ValueError("Kenar haritası Hough girdisiyle aynı boyutta ve 8 bit olmalı.")
    height, width = denoised.shape
    found = cv2.HoughCircles(
        denoised, cv2.HOUGH_GRADIENT_ALT, config.dp, config.min_distance_px,
        param1=config.gradient_threshold, param2=config.circle_quality,
        minRadius=config.min_radius_px, maxRadius=config.max_radius_px,
    )
    circles = np.empty((0, 3)) if found is None else found[0].astype(float)
    inside = (
        (0 <= circles[:, 0]) & (circles[:, 0] < width)
        & (0 <= circles[:, 1]) & (circles[:, 1] < height)
    )
    circles = circles[inside]
    scores = edge_confidence(circles, edges, config.edge_tolerance_px)
    retained = retain_candidates(circles, scores, config)
    circles, scores = circles[retained], scores[retained]

    distances = np.linalg.norm(circles[:, None, :2] - circles[None, :, :2], axis=2)
    np.fill_diagonal(distances, np.inf)
    extras = [
        {
            "edge_confidence": float(score),
            "nearest_neighbor_distance_px": float(distances[i].min()) if len(circles) > 1 else None,
        }
        for i, score in enumerate(scores)
    ]
    return build_geometry_record(image_id, width, height, circles, "hough", extras)


def detect_preprocessed(
    image_id: str,
    stages: dict[str, np.ndarray],
    preprocessing: PreprocessingConfig,
    hough: HoughConfig,
) -> dict:
    """Ön işleme adımlarından Hough girdisini ve ölçüm kenar haritasını seçer."""
    grayscale_stage = "closed" if preprocessing.morphology_stage == "before_canny" else "denoised"
    return detect_craters(image_id, stages[grayscale_stage], stages["edges"], hough)


def detect_image(image_id: str, image: str | Path, config_path: str | Path) -> dict:
    """Ayar dosyasında sabitlenen profille tek görüntüyü işler."""
    settings = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    preprocessing = PreprocessingConfig(**settings["preprocessing"])
    hough = settings["hough"].copy()
    profiles = hough.pop("profiles")
    selected = hough.pop("selected_profile")
    config = HoughConfig(**hough, circle_quality=profiles[selected])
    return detect_preprocessed(image_id, preprocess_image(image, preprocessing), preprocessing, config)
