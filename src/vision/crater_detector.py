"""Hough çember adayları ve piksel uzayında aday ölçümleri (V06–V09)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.dataset.annotation_utils import build_geometry_record
from src.evaluation.circle_iou import circle_iou, pairwise_iou
from src.vision.candidate_contrast import directional_contrast, interior_contrast_ratio
from src.vision.preprocessing import PreprocessingConfig, preprocess_image
from src.vision.ring_proposals import RingProposalConfig, ring_proposals, visible_arc_proposals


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
    radius_bands_px: tuple[tuple[int, int], ...] = ()
    min_radial_support: float = 0
    large_radius_radial_support: tuple[float, float] | None = None
    ring: RingProposalConfig | None = None
    min_interior_contrast_ratio: float = 0
    recovery_ring: RingProposalConfig | None = None
    large_ring: RingProposalConfig | None = None

    def __post_init__(self) -> None:
        numeric = [
            value for key, value in vars(self).items()
            if key not in {"radius_bands_px", "large_radius_radial_support", "ring", "recovery_ring", "large_ring"}
        ]
        if not np.isfinite(numeric).all():
            raise ValueError("Hough ayarları sonlu olmalı.")
        if self.dp < 1 or min(self.min_distance_px, self.gradient_threshold) <= 0:
            raise ValueError("Hough çözünürlüğü, merkez uzaklığı veya gradyan eşiği geçersiz.")
        if not 1 <= self.min_radius_px <= self.max_radius_px:
            raise ValueError("Hough yarıçap aralığı geçersiz.")
        if self.edge_tolerance_px <= 0 or not 0 <= self.min_edge_confidence <= 1:
            raise ValueError("Kenar desteği ayarları geçersiz.")
        if not 0 <= self.min_radial_support <= 1:
            raise ValueError("Radyal gradyan desteği [0, 1] aralığında olmalı.")
        if self.min_interior_contrast_ratio < 0:
            raise ValueError("İç kontrast oranı eşiği negatif olamaz.")
        if not 0 < self.duplicate_iou <= 1:
            raise ValueError("Yinelenen aday IoU eşiği (0, 1] aralığında olmalı.")
        if not 0 < self.circle_quality < 1:
            raise ValueError("Hough dairesellik eşiği (0, 1) aralığında olmalı.")
        if self.large_radius_radial_support is not None:
            radius, support = self.large_radius_radial_support
            if not self.min_radius_px < radius <= self.max_radius_px or not 0 <= support <= 1:
                raise ValueError("Büyük yarıçap için radyal destek ayarı geçersiz.")
        for low, high in self.radius_bands_px:
            if not self.min_radius_px <= low <= high <= self.max_radius_px:
                raise ValueError("Hough yarıçap bandı yapılandırılan aralığın dışında.")
        for ring in (self.ring, self.recovery_ring, self.large_ring):
            if ring is not None and ring.min_radius_px is not None and not (
                self.min_radius_px <= ring.min_radius_px <= self.max_radius_px
            ):
                raise ValueError("Halka alt yarıçapı yapılandırılan aralığın dışında.")


def load_hough_profiles(settings: dict) -> tuple[str, dict[str, HoughConfig]]:
    defaults = settings.copy()
    profiles = defaults.pop("profiles")
    selected = defaults.pop("selected_profile")
    configs = {}
    for name, profile in profiles.items():
        overrides = profile if isinstance(profile, dict) else {"circle_quality": profile}
        parameters = defaults | overrides
        for field in ("ring", "recovery_ring", "large_ring"):
            if parameters.get(field) is not None:
                parameters[field] = RingProposalConfig(**parameters[field])
        configs[name] = HoughConfig(**parameters)
    return selected, configs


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


def radial_gradient_support(circles: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Estimate the visible rim fraction supported by a radial Sobel gradient."""
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    dx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1)
    height, width = gray.shape
    angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    cos, sin = np.cos(angles), np.sin(angles)
    offsets = np.arange(-2, 3)[:, None]
    scores = np.zeros(len(circles))
    for index, (x, y, radius) in enumerate(circles):
        xs = np.rint(x + (radius + offsets) * cos).astype(int)
        ys = np.rint(y + (radius + offsets) * sin).astype(int)
        visible = (0 <= xs) & (xs < width) & (0 <= ys) & (ys < height)
        gx = dx[ys.clip(0, height - 1), xs.clip(0, width - 1)]
        gy = dy[ys.clip(0, height - 1), xs.clip(0, width - 1)]
        magnitude = np.hypot(gx, gy)
        radial = np.abs(gx * cos + gy * sin)
        aligned = visible & (magnitude >= 10) & (radial >= 0.85 * magnitude)
        visible_rays = visible.any(axis=0).sum()
        if visible_rays:
            scores[index] = aligned.any(axis=0).sum() / visible_rays
    return scores


def add_ring_candidates(
    circles: np.ndarray,
    scores: np.ndarray,
    gray: np.ndarray,
    edges: np.ndarray,
    hough: HoughConfig,
    config: RingProposalConfig,
    *,
    visible_arc: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Add independent ring peaks in score order, preserving retained Hough circles."""
    propose = visible_arc_proposals if visible_arc else ring_proposals
    candidates = propose(gray, config.min_radius_px or hough.min_radius_px, hough.max_radius_px, config.min_score)
    edge_scores = edge_confidence(candidates, edges, config.edge_tolerance_px or hough.edge_tolerance_px)
    supported = edge_scores >= config.min_edge_support
    candidates, edge_scores = candidates[supported], edge_scores[supported]
    radial = radial_gradient_support(candidates, gray)
    eligible = (radial >= config.min_radial_support) & (
        pairwise_iou(candidates, circles) < hough.duplicate_iou
    ).all(axis=1)
    candidates, edge_scores = candidates[eligible], edge_scores[eligible]
    if config.min_interior_contrast or config.min_interior_contrast_ratio or config.min_extra_complete_contrast:
        interior, exterior = directional_contrast(gray, candidates)
        eligible = (interior >= config.min_interior_contrast) & (
            interior >= config.min_interior_contrast_ratio * (exterior + 1)
        )
        candidates, edge_scores = candidates[eligible], edge_scores[eligible]
        interior = interior[eligible]
    retained = []
    for index, candidate in enumerate(candidates):
        if all(circle_iou(candidate, candidates[j]) < hough.duplicate_iou for j in retained):
            retained.append(index)
            if len(retained) == config.max_additions:
                break
    if config.min_extra_complete_contrast and retained:
        centers = candidates[:, :2]
        distance_to_border = np.minimum(centers, np.asarray(gray.shape[::-1]) - 1 - centers).min(axis=1)
        complete = candidates[:, 2] <= distance_to_border
        # A clipped rim and a full circle compete for the same score rank.
        if not complete[retained[0]]:
            for index in np.flatnonzero(complete & (interior >= config.min_extra_complete_contrast)):
                if all(circle_iou(candidates[index], candidates[j]) < hough.duplicate_iou for j in retained):
                    retained.append(index)
                    break
    return np.vstack((circles, candidates[retained])), np.concatenate((scores, edge_scores[retained]))


def detect_craters(
    image_id: str,
    denoised: np.ndarray,
    edges: np.ndarray,
    config: HoughConfig,
    scale: float = 1,
    native_gray: np.ndarray | None = None,
    *,
    hough_cache: dict | None = None,
) -> dict:
    """Hough'u gri görüntüde çalıştırır ve filtrelenen adayları ortak şemada döndürür."""
    if denoised.ndim != 2 or denoised.dtype != np.uint8 or denoised.size == 0:
        raise ValueError("Hough girdisi boş olmayan 8 bit gri görüntü olmalı.")
    expected_shape = tuple(round(size * scale) for size in edges.shape)
    if edges.ndim != 2 or edges.dtype != np.uint8 or denoised.shape != expected_shape:
        raise ValueError("Kenar haritası özgün görüntü boyutunda ve 8 bit olmalı.")
    height, width = edges.shape
    if (config.min_radial_support or config.large_radius_radial_support is not None
            or config.ring or config.min_interior_contrast_ratio or config.recovery_ring or config.large_ring):
        if native_gray is None or native_gray.shape != edges.shape or native_gray.dtype != np.uint8:
            raise ValueError("Radyal değerlendirme özgün boyutta 8 bit gri görüntü gerektirir.")
    bands = config.radius_bands_px or ((config.min_radius_px, config.max_radius_px),)
    detections = []
    for low, high in bands:
        distance = max(config.min_distance_px, low) if config.radius_bands_px else config.min_distance_px
        min_radius, max_radius = round(low * scale), round(high * scale)
        min_distance = distance * scale
        key = (config.dp, min_distance, config.gradient_threshold, config.circle_quality, min_radius, max_radius)
        if hough_cache is None or key not in hough_cache:
            found = cv2.HoughCircles(
                denoised, cv2.HOUGH_GRADIENT_ALT, config.dp, min_distance,
                param1=config.gradient_threshold, param2=config.circle_quality,
                minRadius=min_radius, maxRadius=max_radius,
            )
            if hough_cache is not None:
                hough_cache[key] = found
        else:
            found = hough_cache[key]
        if found is not None:
            detections.append(found[0])
    circles = np.concatenate(detections).astype(float) / scale if detections else np.empty((0, 3))
    # OpenCV resize aligns pixel centers with a half-pixel offset.
    circles[:, :2] += 0.5 / scale - 0.5
    inside = (
        (0 <= circles[:, 0]) & (circles[:, 0] < width)
        & (0 <= circles[:, 1]) & (circles[:, 1] < height)
    )
    circles = circles[inside]
    scores = edge_confidence(circles, edges, config.edge_tolerance_px)
    if config.min_radial_support or config.large_radius_radial_support is not None:
        supported = scores >= config.min_edge_confidence
        circles, scores = circles[supported], scores[supported]
        radial = radial_gradient_support(circles, native_gray)
        threshold = config.min_radial_support
        if config.large_radius_radial_support is not None:
            radius, support = config.large_radius_radial_support
            threshold = np.where(circles[:, 2] >= radius, support, threshold)
        eligible = radial >= threshold
        circles = circles[eligible]
        scores = scores[eligible]
    retained = retain_candidates(circles, scores, config)
    circles, scores = circles[retained], scores[retained]
    if config.ring is not None:
        circles, scores = add_ring_candidates(circles, scores, native_gray, edges, config, config.ring)
    if config.min_interior_contrast_ratio and len(circles):
        contrast = interior_contrast_ratio(native_gray, circles)
        accepted = contrast >= config.min_interior_contrast_ratio
        circles, scores = circles[accepted], scores[accepted]
    if config.recovery_ring is not None:
        circles, scores = add_ring_candidates(circles, scores, native_gray, edges, config, config.recovery_ring)
    if config.large_ring is not None:
        circles, scores = add_ring_candidates(
            circles, scores, native_gray, edges, config, config.large_ring, visible_arc=True,
        )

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
    *,
    hough_cache: dict | None = None,
) -> dict:
    """Ön işleme girdilerini seçer. Bir önbellek yalnızca aynı görüntü için paylaşılabilir."""
    grayscale_stage = "closed" if preprocessing.morphology_stage == "before_canny" else "denoised"
    edges = stages.get("scoring_edges", stages["edges"])
    return detect_craters(
        image_id, stages[grayscale_stage], edges, hough, preprocessing.detection_scale, stages["gray"],
        hough_cache=hough_cache,
    )


def detect_image(image_id: str, image: str | Path, config_path: str | Path) -> dict:
    """Ayar dosyasında sabitlenen profille tek görüntüyü işler."""
    settings = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    preprocessing = PreprocessingConfig(**settings["preprocessing"])
    selected, configs = load_hough_profiles(settings["hough"])
    config = configs[selected]
    return detect_preprocessed(image_id, preprocess_image(image, preprocessing), preprocessing, config)
