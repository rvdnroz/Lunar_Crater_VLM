"""Tahmin–referans krater eşleştirme (D16, D17).

* ``match_iou``: Macar algoritmasıyla bire bir eşleştirme, IoU ≥ eşik (birincil).
* ``match_soft``: merkez uzaklığı ≤ 0,25·r_ref ve yarıçap bağıl farkı ≤ %25 (ikincil).
* ``match_center``: yalnızca merkez içeren yanıtlar (konum sorusu, P01) ve
  kopyalama oranı (D21) için merkez uzaklığı tabanlı eşleştirme.

IoU eşiğinin uygulanması (``match_iou``):

* ``threshold_before_assignment=False`` (VARSAYILAN, araştırma önerisi §2.7):
  Macar algoritması tüm çiftlerde ``1 − IoU`` maliyetini en küçükler, ardından
  IoU ≥ eşik olan atamalar eşleşmiş sayılır.
* ``threshold_before_assignment=True`` (duyarlılık analizi): eşiği geçemeyen
  çiftler atamadan önce geçersiz sayılır; toplam IoU'yu büyütmek uğruna geçerli
  bir eşleşmenin kaçırılması önlenir. Yalnızca ikincil analizde raporlanmalıdır.

Tüm girdiler piksel uzayındadır: daireler (N,3) ``[x, y, r]``, merkezler (N,2).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .circle_iou import _as_circles, pairwise_iou

# Geçersiz çiftler için atama maliyeti; geçerli maliyetlerden her zaman büyük.
_INVALID = 1e6


@dataclass
class MatchResult:
    """Eşleştirme sonucu. ``pairs`` (tahmin_idx, referans_idx) çiftleridir."""

    pairs: list[tuple[int, int]]
    scores: list[float]
    n_pred: int
    n_ref: int
    method: str
    unmatched_pred: list[int] = field(default_factory=list)
    unmatched_ref: list[int] = field(default_factory=list)

    @property
    def tp(self) -> int:
        return len(self.pairs)

    @property
    def fp(self) -> int:
        return self.n_pred - self.tp

    @property
    def fn(self) -> int:
        return self.n_ref - self.tp


def _assign(
    cost: np.ndarray,
    valid: np.ndarray,
    score: np.ndarray,
    n: int,
    m: int,
    method: str,
    mask_before_assignment: bool = True,
) -> MatchResult:
    """Macar ataması. ``valid`` dışındaki atamalar sonuçtan çıkarılır.

    ``mask_before_assignment=False`` ise geçersiz çiftler de gerçek maliyetleriyle
    atamaya katılır ve yalnızca sonradan elenir.
    """
    pairs: list[tuple[int, int]] = []
    scores: list[float] = []
    if n and m and valid.any():
        c = np.where(valid, cost, _INVALID) if mask_before_assignment else cost
        rows, cols = linear_sum_assignment(c)
        for i, j in zip(rows, cols):
            if valid[i, j]:
                pairs.append((int(i), int(j)))
                scores.append(float(score[i, j]))
    mp = {i for i, _ in pairs}
    mr = {j for _, j in pairs}
    return MatchResult(
        pairs=pairs,
        scores=scores,
        n_pred=n,
        n_ref=m,
        method=method,
        unmatched_pred=[i for i in range(n) if i not in mp],
        unmatched_ref=[j for j in range(m) if j not in mr],
    )


def match_iou(
    pred,
    ref,
    iou_threshold: float = 0.5,
    threshold_before_assignment: bool = False,
) -> MatchResult:
    """Daire IoU ≥ eşik ile bire bir Macar eşleştirmesi. ``scores`` = IoU.

    Varsayılan davranış araştırma önerisindeki tanımdır (önce ata, sonra ele).
    """
    pred, ref = _as_circles(pred), _as_circles(ref)
    iou = pairwise_iou(pred, ref)
    valid = iou >= iou_threshold
    method = "iou_prefilter" if threshold_before_assignment else "iou"
    return _assign(1.0 - iou, valid, iou, len(pred), len(ref), method, threshold_before_assignment)


def match_soft(pred, ref, center_factor: float = 0.25, radius_tolerance: float = 0.25) -> MatchResult:
    """Yumuşak eşleştirme. ``scores`` = merkez uzaklığı / r_ref (küçük daha iyi).

    Geçerlilik: ``d ≤ center_factor·r_ref`` ve ``|r_p − r_ref| / r_ref ≤ radius_tolerance``.
    """
    pred, ref = _as_circles(pred), _as_circles(ref)
    n, m = len(pred), len(ref)
    if n == 0 or m == 0:
        return _assign(np.zeros((n, m)), np.zeros((n, m), bool), np.zeros((n, m)), n, m, "soft")
    d = np.hypot(pred[:, None, 0] - ref[None, :, 0], pred[:, None, 1] - ref[None, :, 1])
    rr = ref[None, :, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        dist_norm = np.where(rr > 0, d / rr, np.inf)
        rad_err = np.where(rr > 0, np.abs(pred[:, None, 2] - rr) / rr, np.inf)
    valid = (dist_norm <= center_factor) & (rad_err <= radius_tolerance)
    # Maliyet: normalize merkez uzaklığı + yarıçap hatası (ikisi de 0–0,25 aralığında).
    cost = np.where(valid, dist_norm + rad_err, _INVALID)
    return _assign(cost, valid, dist_norm, n, m, "soft")


def match_center(pred_xy, ref, max_distance_factor: float = 1.0) -> MatchResult:
    """Yalnızca merkez içeren tahminleri referans dairelere eşleştirir.

    Geçerlilik: tahmin merkezi ile referans merkezi arası uzaklık
    ``≤ max_distance_factor · r_ref``. Varsayılan (1,0) "tahmin merkezi referans
    kraterin içinde" anlamına gelir. Bu ölçüt P01 kararına kadar GEÇİCİDİR.
    ``ref`` (M,3) piksel daire dizisidir.
    """
    p = np.asarray(pred_xy, dtype=float)
    p = np.zeros((0, 2)) if p.size == 0 else p.reshape(-1, p.shape[-1])[:, :2]
    ref = _as_circles(ref)
    n, m = len(p), len(ref)
    if n == 0 or m == 0:
        return _assign(np.zeros((n, m)), np.zeros((n, m), bool), np.zeros((n, m)), n, m, "center")
    d = np.hypot(p[:, None, 0] - ref[None, :, 0], p[:, None, 1] - ref[None, :, 1])
    rr = ref[None, :, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        dist_norm = np.where(rr > 0, d / rr, np.inf)
    valid = dist_norm <= max_distance_factor
    return _assign(dist_norm, valid, dist_norm, n, m, "center")


def match_points(pred_xy, ref_xy, max_distance_px: float) -> MatchResult:
    """İki merkez kümesini sabit piksel eşiğiyle eşleştirir (kopyalama oranı vb.)."""
    p, r = _as_points(pred_xy), _as_points(ref_xy)
    n, m = len(p), len(r)
    if n == 0 or m == 0:
        return _assign(np.zeros((n, m)), np.zeros((n, m), bool), np.zeros((n, m)), n, m, "points")
    d = np.hypot(p[:, None, 0] - r[None, :, 0], p[:, None, 1] - r[None, :, 1])
    return _assign(d, d <= max_distance_px, d, n, m, "points")


def _as_points(arr) -> np.ndarray:
    """(N,2) veya (N,3) diziyi (N,2) merkez dizisine çevirir (yarıçap sütunu atılır)."""
    a = np.asarray(arr, dtype=float)
    if a.size == 0:
        return np.zeros((0, 2))
    a = a.reshape(1, -1) if a.ndim == 1 else a
    if a.ndim != 2 or a.shape[1] < 2:
        raise ValueError(f"Nokta dizisi (N,2) veya (N,3) olmalı, gelen şekil: {a.shape}")
    return a[:, :2]
