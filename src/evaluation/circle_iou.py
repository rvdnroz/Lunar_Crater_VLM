"""Analitik daire kesişimi ve IoU (D15).

Tüm hesaplar PİKSEL uzayında yapılır. Normalize koordinatlar (x, y, r) önce
``src.dataset.annotation_utils.craters_to_pixels`` ile piksele çevrilmelidir;
kare olmayan görüntülerde normalize uzayda IoU hesaplamak yanlıştır.

Bir daire ``(x, y, r)`` üçlüsüyle temsil edilir.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

Circle = Sequence[float]


def circle_intersection_area(c1: Circle, c2: Circle) -> float:
    """İki dairenin kesişim alanını analitik olarak döndürür."""
    x1, y1, r1 = (float(v) for v in c1)
    x2, y2, r2 = (float(v) for v in c2)
    if r1 < 0 or r2 < 0:
        raise ValueError("Yarıçap negatif olamaz.")
    if r1 == 0 or r2 == 0:
        return 0.0

    d = math.hypot(x2 - x1, y2 - y1)
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return math.pi * min(r1, r2) ** 2

    # Kısmi kesişim: iki dairesel kesitin toplamı.
    a1 = (d * d + r1 * r1 - r2 * r2) / (2 * d * r1)
    a2 = (d * d + r2 * r2 - r1 * r1) / (2 * d * r2)
    a1 = min(1.0, max(-1.0, a1))
    a2 = min(1.0, max(-1.0, a2))
    k = (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2)
    return (
        r1 * r1 * math.acos(a1)
        + r2 * r2 * math.acos(a2)
        - 0.5 * math.sqrt(max(0.0, k))
    )


def circle_iou(c1: Circle, c2: Circle) -> float:
    """İki dairenin kesişim/birleşim oranı (0–1). Sıfır alanlı dairede 0 döner."""
    r1, r2 = float(c1[2]), float(c2[2])
    inter = circle_intersection_area(c1, c2)
    union = math.pi * (r1 * r1 + r2 * r2) - inter
    if union <= 0:
        return 0.0
    return inter / union


def pairwise_iou(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """(N,3) tahmin ve (M,3) referans daireleri için (N,M) IoU matrisi.

    Vektörleştirilmiştir; boş girdilerde uygun boyutlu boş matris döner.
    """
    pred = _as_circles(pred)
    ref = _as_circles(ref)
    n, m = len(pred), len(ref)
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=float)

    x1, y1, r1 = (pred[:, i][:, None] for i in range(3))
    x2, y2, r2 = (ref[:, i][None, :] for i in range(3))
    d = np.hypot(x2 - x1, y2 - y1)
    r1b, r2b = np.broadcast_to(r1, d.shape), np.broadcast_to(r2, d.shape)

    inter = np.zeros_like(d)
    contained = d <= np.abs(r1b - r2b)
    inter[contained] = np.pi * np.minimum(r1b, r2b)[contained] ** 2

    partial = (d < r1b + r2b) & ~contained & (r1b > 0) & (r2b > 0)
    if partial.any():
        dp, a, b = d[partial], r1b[partial], r2b[partial]
        c1 = np.clip((dp**2 + a**2 - b**2) / (2 * dp * a), -1.0, 1.0)
        c2 = np.clip((dp**2 + b**2 - a**2) / (2 * dp * b), -1.0, 1.0)
        k = (-dp + a + b) * (dp + a - b) * (dp - a + b) * (dp + a + b)
        inter[partial] = (
            a**2 * np.arccos(c1) + b**2 * np.arccos(c2) - 0.5 * np.sqrt(np.clip(k, 0, None))
        )

    # Sıfır yarıçaplı daireler kesişim üretmez.
    inter[(r1b == 0) | (r2b == 0)] = 0.0
    union = np.pi * (r1b**2 + r2b**2) - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / union, 0.0)
    return np.clip(iou, 0.0, 1.0)


def _as_circles(arr) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    if a.size == 0:
        return np.zeros((0, 3), dtype=float)
    a = a.reshape(-1, 3) if a.ndim == 1 else a
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(f"Daire dizisi (N,3) olmalı, gelen şekil: {a.shape}")
    if (a[:, 2] < 0).any():
        raise ValueError("Yarıçap negatif olamaz.")
    return a
