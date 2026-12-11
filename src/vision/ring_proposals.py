"""Find circle proposals from radial gradients at native image resolution."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class RingProposalConfig:
    min_score: float
    min_edge_support: float
    min_radial_support: float
    max_additions: int
    min_interior_contrast: float = 0
    min_interior_contrast_ratio: float = 0
    min_radius_px: int | None = None
    edge_tolerance_px: float | None = None
    min_extra_complete_contrast: float = 0

    def __post_init__(self) -> None:
        if not np.isfinite(self.min_score) or self.min_score <= 0:
            raise ValueError("Halka skoru eşiği pozitif ve sonlu olmalı.")
        if not all(0 <= support <= 1 for support in (self.min_edge_support, self.min_radial_support)):
            raise ValueError("Halka destek eşikleri [0, 1] aralığında olmalı.")
        if type(self.max_additions) is not int or self.max_additions < 1:
            raise ValueError("Ek halka aday sınırı pozitif tam sayı olmalı.")
        for threshold in (
            self.min_interior_contrast, self.min_interior_contrast_ratio, self.min_extra_complete_contrast,
        ):
            if not np.isfinite(threshold) or threshold < 0:
                raise ValueError("Halka kontrast eşikleri sonlu ve negatif olmayan değerler olmalı.")
        if self.min_radius_px is not None and (
            type(self.min_radius_px) is not int or self.min_radius_px < 1
        ):
            raise ValueError("Halka alt yarıçapı pozitif tam sayı olmalı.")
        if self.edge_tolerance_px is not None and (
            not np.isfinite(self.edge_tolerance_px) or self.edge_tolerance_px <= 0
        ):
            raise ValueError("Halka kenar toleransı pozitif ve sonlu olmalı.")


def _ring_score_maps(
    gray: np.ndarray, radii: Iterable[int], *, visible_arc: bool,
) -> Iterator[tuple[int, np.ndarray]]:
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.2)
    dx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1)
    magnitude = np.maximum(np.hypot(dx, dy), 25)
    gx, gy = dx / magnitude, dy / magnitude
    horizontal = (gx * gx - gy * gy) / 2
    diagonal = gx * gy
    energy = (gx * gx + gy * gy) / 2

    def correlate(image: np.ndarray, weights: np.ndarray) -> np.ndarray:
        return cv2.filter2D(image, -1, weights.astype(np.float32), borderType=cv2.BORDER_CONSTANT)

    footprint = np.ones(gray.shape, dtype=np.float32) if visible_arc else None
    for radius in radii:
        width = max(1.6, 0.15 * radius) if visible_arc else 1.6
        limit = int(radius + width) + 2
        y, x = np.mgrid[-limit:limit + 1, -limit:limit + 1]
        angle = np.arctan2(y, x)
        rim = np.maximum(0, 1 - np.abs(np.hypot(x, y) - radius) / width)
        rim /= rim.sum()
        cos, sin = np.cos(angle), np.sin(angle)

        # Radial energy with a penalty for isotropic texture. The signed term
        # rewards a coherent bright/dark pattern at any illumination direction.
        score = correlate(horizontal, rim * np.cos(2 * angle))
        score += correlate(diagonal, rim * np.sin(2 * angle))
        score += 0.5 * correlate(energy, rim)
        signed_x = correlate(gx, rim * cos**2) + correlate(gy, rim * cos * sin)
        signed_y = correlate(gy, rim * sin**2) + correlate(gx, rim * cos * sin)
        signed = np.hypot(signed_x, signed_y)
        if footprint is None:
            score += signed
        else:
            # Normalize by the available rim without rewarding tiny visible arcs.
            visible = correlate(footprint, rim)
            score = (score + 0.65 * signed) / np.maximum(visible, 0.45)
            score[visible < 0.42] = -np.inf
        yield radius, score


def _ranked_peaks(
    maps: Iterator[tuple[int, np.ndarray]],
    min_score: float, window_fraction: float, per_radius: int, limit: int,
) -> np.ndarray:
    peaks = []
    for radius, score in maps:
        window = max(3, int(radius * window_fraction) // 2 * 2 + 1)
        local_max = cv2.dilate(score, np.ones((window, window), dtype=np.uint8))
        ys, xs = np.where((score >= min_score) & (score == local_max))
        values = score[ys, xs]
        order = np.argsort(values)[-per_radius:]
        peaks.extend((xs[i], ys[i], radius, values[i]) for i in order)

    peaks.sort(key=lambda peak: -peak[3])
    return np.asarray(peaks[:limit], dtype=float).reshape(-1, 4)[:, :3]


def ring_proposals(gray: np.ndarray, min_radius: int, max_radius: int, min_score: float) -> np.ndarray:
    """Return up to 450 peaks as native (x, y, radius), ordered by ring score."""
    radii = (4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 19, 22, 26, 31, 37, 45, 55)
    radii = sorted({min_radius, max_radius, *(r for r in radii if min_radius <= r <= max_radius)})
    maps = _ring_score_maps(gray, radii, visible_arc=False)
    return _ranked_peaks(maps, min_score, window_fraction=0.6, per_radius=120, limit=450)


def visible_arc_proposals(
    gray: np.ndarray, min_radius: int, max_radius: int, min_score: float,
) -> np.ndarray:
    """Scan large radii with a rim width that grows with the radius."""
    radii = range(min_radius, max_radius + 1, 2)
    maps = _ring_score_maps(gray, radii, visible_arc=True)
    return _ranked_peaks(maps, min_score, window_fraction=0.5, per_radius=35, limit=400)
