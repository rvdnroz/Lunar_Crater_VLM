"""Geometrik performans metrikleri (D18–D23).

Görüntü düzeyinde ``evaluate_image`` tek bir arayüzdür: VLM yanıtları ve K1
dedektör çıktıları aynı fonksiyondan geçer (D23).

Boş küme kuralları (P06, karar K5 — docs/EXPERIMENT_PROTOCOL.md):

* Referans ve tahmin ikisi de boş → precision = recall = F1 = 1.
* Tahmin boş, referans dolu → precision tanımsız (NaN), recall = 0, F1 = 0.
* Referans boş, tahmin dolu → recall tanımsız (NaN), precision = 0, F1 = 0.

Ayrıştırılamayan yanıtlar (D22, araştırma önerisi §2.6):

* ``"empty"`` (birincil analiz): yanıt "sıfır krater" sayılır; sayım hatası
  referans sayıya eşit olur, eşleşme oluşmaz.
* ``"exclude"`` (ikincil analiz): metrikler NaN, ``included=False``.

Eşleştirme (araştırma önerisi §2.7): birincil IoU ≥ 0,5 (Macar, maliyet 1 − IoU,
önce ata sonra ele); ikincil yumuşak eşleşme. Kopyalama oranı yumuşak eşleşmeyle
hesaplanır.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .circle_iou import _as_circles
from .matching import MatchResult, match_center, match_iou, match_soft

NAN = float("nan")
EMPTY_POLICY = {"both_empty_score": 1.0}
PARSE_FAILURE_POLICIES = ("empty", "exclude")
SIZE_REF_TOP_K = 3                  # Karar K2: boyut sorusu referansı = en büyük 3 krater
SMALL_DIAMETER_PX = (8.0, 16.0)     # Karar K4: küçük krater alt grubu (çap, px)


# ---------------------------------------------------------------------------
# Temel metrikler
# ---------------------------------------------------------------------------

def count_absolute_error(pred_count: float | None, ref_count: int) -> float:
    """|tahmin − referans|; tahmin yoksa NaN."""
    if pred_count is None or (isinstance(pred_count, float) and math.isnan(pred_count)):
        return NAN
    return abs(float(pred_count) - float(ref_count))


def count_mae(errors: Iterable[float]) -> float:
    """NaN olmayan mutlak hataların ortalaması."""
    arr = np.asarray(list(errors), dtype=float)
    arr = arr[~np.isnan(arr)]
    return float(arr.mean()) if arr.size else NAN


def precision_recall_f1(tp: int, n_pred: int, n_ref: int, both_empty_score: float | None = None) -> tuple[float, float, float]:
    """Boş küme kurallarıyla precision, recall, F1."""
    if tp > min(n_pred, n_ref) or tp < 0:
        raise ValueError("tp, n_pred ve n_ref ile tutarsız.")
    if both_empty_score is None:
        both_empty_score = EMPTY_POLICY["both_empty_score"]
    if n_pred == 0 and n_ref == 0:
        return both_empty_score, both_empty_score, both_empty_score
    precision = tp / n_pred if n_pred else NAN
    recall = tp / n_ref if n_ref else NAN
    if tp == 0:
        return precision, recall, 0.0
    return precision, recall, 2 * tp / (n_pred + n_ref)


def radius_relative_errors(match: MatchResult, pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Eşleşen çiftlerde |r_p − r_ref| / r_ref (D19)."""
    pred, ref = _as_circles(pred), _as_circles(ref)
    if not match.pairs:
        return np.zeros(0)
    pi, ri = map(np.asarray, zip(*match.pairs))
    return np.abs(pred[pi, 2] - ref[ri, 2]) / ref[ri, 2]


def hallucination_stats(match: MatchResult) -> dict[str, Any]:
    """Referansla eşleşmeyen tahmin istatistikleri (D20).

    ``hallucination_rate`` tahminsiz görüntüde tanımsızdır (NaN);
    ``hallucination_any`` ise tahmin yoksa False'tur (McNemar için ikili gösterge).
    """
    n_unmatched = match.fp
    return {
        "n_hallucinated": n_unmatched,
        "hallucination_rate": n_unmatched / match.n_pred if match.n_pred else NAN,
        "hallucination_any": bool(n_unmatched > 0),
    }


def copy_rate(
    pred: np.ndarray,
    evidence: np.ndarray,
    center_factor: float = 0.25,
    radius_tolerance: float = 0.25,
) -> float:
    """Kopyalama oranı (D21, araştırma önerisi §2.7).

    Modelin bildirdiği kraterlerden, modele verilen bir adayla (``evidence``,
    (M,3) piksel daire) YUMUŞAK EŞLEŞME ölçütünü sağlayanların oranı.
    Bire bir Macar eşleştirmesi yapılır.

    * Tahmin yarıçap içeriyorsa (N,3): merkez uzaklığı ≤ 0,25·r_aday ve
      yarıçap bağıl farkı ≤ %25.
    * Tahmin yalnızca merkezse (N,2; konum sorusu): yalnızca merkez koşulu
      (≤ 0,25·r_aday) uygulanır.

    Tahmin yoksa NaN.
    """
    p = np.asarray(pred, dtype=float)
    p = np.zeros((0, 3)) if p.size == 0 else (p.reshape(1, -1) if p.ndim == 1 else p)
    ev = _as_circles(evidence)
    if p.shape[1] >= 3:
        m = match_soft(p[:, :3], ev, center_factor, radius_tolerance)
    else:
        m = match_center(p[:, :2], ev, center_factor)
    return m.tp / m.n_pred if m.n_pred else NAN


def largest_k(circles: np.ndarray, k: int) -> np.ndarray:
    """Yarıçapı en büyük ``k`` daireyi döndürür (boyut sorusu: "en büyük üç krater")."""
    c = _as_circles(circles)
    if k <= 0:
        return c[:0]
    order = np.argsort(-c[:, 2], kind="stable")
    return c[order[:k]]


def pooled_hallucination_rate(n_hallucinated: Iterable[int], n_pred: Iterable[int]) -> float:
    """Tüm görüntülerde toplam eşleşmeyen tahmin / toplam tahmin.

    Tanımsız (NaN) satırlar (ör. sayım sorusu) atlanır; tanımlı satır yoksa NaN.
    """
    h = np.asarray(list(n_hallucinated), dtype=float)
    n = np.asarray(list(n_pred), dtype=float)
    ok = ~(np.isnan(h) | np.isnan(n))
    total = n[ok].sum()
    return float(h[ok].sum() / total) if total else NAN


# ---------------------------------------------------------------------------
# Görüntü düzeyi değerlendirme
# ---------------------------------------------------------------------------

def _match(pred: np.ndarray, ref: np.ndarray, method: str, **kw) -> MatchResult:
    if method == "iou":
        return match_iou(pred, ref, kw.get("iou_threshold", 0.5), kw.get("threshold_before_assignment", False))
    if method == "soft":
        return match_soft(pred, ref, kw.get("center_factor", 0.25), kw.get("radius_tolerance", 0.25))
    if method == "center":
        return match_center(pred, ref, kw.get("max_distance_factor", 1.0))
    raise ValueError(f"Bilinmeyen eşleştirme yöntemi: {method}")


def evaluate_image(
    ref_px: np.ndarray,
    pred_px: np.ndarray | None = None,
    pred_count: float | None = None,
    parse_failed: bool = False,
    parse_failure_policy: str = "empty",
    method: str | None = None,
    evidence_px: np.ndarray | None = None,
    ref_top_k: int | None = None,
    **match_kwargs: Any,
) -> dict[str, Any]:
    """Tek görüntü için tüm geometrik metrikleri hesaplar.

    Args:
        ref_px: (M,3) referans daireleri, piksel.
        pred_px: (N,3) daire ya da (N,2) merkez tahminleri, piksel. Karar K1 (P01):
            konum sorusu yarıçap da ister; birincil ölçüt IoU. Yarıçapsız (N,2)
            yanıtlar ikincil olarak ``"center"`` eşleştirmesiyle değerlendirilir.
        pred_count: sayım sorusunun yanıtı. Verilmezse ``len(pred_px)`` kullanılır.
        parse_failed: yanıt ayrıştırılamadıysa True.
        parse_failure_policy: ``"empty"`` (birincil) veya ``"exclude"`` (ikincil).
        method: ``"iou"``, ``"soft"`` veya ``"center"``; None ise girdiye göre seçilir.
        evidence_px: modele verilen aday geometrisi (B2/B3/K2), (M,3) piksel →
            kopyalama oranı yumuşak eşleşmeyle hesaplanır.
        ref_top_k: verilirse referans yalnızca en büyük ``k`` kraterle sınırlanır
            (boyut sorusu, karar K2: ``SIZE_REF_TOP_K = 3``).
        **match_kwargs: ``iou_threshold``, ``threshold_before_assignment``,
            ``center_factor``, ``radius_tolerance``, ``max_distance_factor``.
    """
    if parse_failure_policy not in PARSE_FAILURE_POLICIES:
        raise ValueError(f"parse_failure_policy {PARSE_FAILURE_POLICIES} içinden olmalı")
    ref = _as_circles(ref_px)
    if ref_top_k is not None:
        ref = largest_k(ref, ref_top_k)
    n_ref = len(ref)

    if parse_failed and parse_failure_policy == "exclude":
        return {
            "included": False, "parse_failed": True, "method": method, "n_ref": n_ref,
            "n_pred": NAN, "pred_count": NAN, "count_abs_error": NAN, "tp": NAN, "fp": NAN,
            "fn": NAN, "precision": NAN, "recall": NAN, "f1": NAN, "mean_iou": NAN,
            "radius_rel_error_mean": NAN, "n_hallucinated": NAN, "hallucination_rate": NAN,
            "hallucination_any": None, "copy_rate": NAN,
        }

    if parse_failed or pred_px is None:
        pred = np.zeros((0, 3))
    else:
        pred = np.asarray(pred_px, dtype=float)
        if pred.size == 0:
            pred = np.zeros((0, 3))
        elif pred.ndim == 1:
            pred = pred.reshape(1, -1)
    has_radius = pred.shape[1] == 3
    if method is None:
        method = "iou" if has_radius else "center"
    if method in ("iou", "soft") and not has_radius:
        raise ValueError(f"'{method}' eşleştirmesi yarıçap gerektirir; tahmin yalnızca merkez içeriyor.")

    m = _match(pred, ref, method, **match_kwargs)
    p, r, f1 = precision_recall_f1(m.tp, m.n_pred, n_ref)

    if parse_failed:
        count = 0.0
    elif pred_count is not None:
        count = float(pred_count)
    else:
        count = float(len(pred))

    out: dict[str, Any] = {
        "included": True,
        "parse_failed": bool(parse_failed),
        "method": method,
        "n_ref": n_ref,
        "n_pred": m.n_pred,
        "pred_count": count,
        "count_abs_error": count_absolute_error(count, n_ref),
        "tp": m.tp,
        "fp": m.fp,
        "fn": m.fn,
        "precision": p,
        "recall": r,
        "f1": f1,
        "mean_iou": float(np.mean(m.scores)) if (m.scores and m.method.startswith("iou")) else NAN,
        "radius_rel_error_mean": NAN,
        **hallucination_stats(m),
        "copy_rate": NAN,
    }
    if has_radius and m.pairs:
        out["radius_rel_error_mean"] = float(radius_relative_errors(m, pred, ref).mean())
    if evidence_px is not None:
        out["copy_rate"] = copy_rate(
            pred,
            evidence_px,
            match_kwargs.get("center_factor", 0.25),
            match_kwargs.get("radius_tolerance", 0.25),
        )
    return out


def evaluate_geometry_record(
    pred_record: Mapping[str, Any],
    ref_record: Mapping[str, Any],
    **kwargs: Any,
) -> dict[str, Any]:
    """K1 dedektör çıktısı gibi ortak şemadaki iki kaydı karşılaştırır (D23)."""
    from src.dataset.annotation_utils import craters_to_pixels

    if pred_record["image_id"] != ref_record["image_id"]:
        raise ValueError("image_id uyuşmuyor.")
    if (pred_record["width"], pred_record["height"]) != (ref_record["width"], ref_record["height"]):
        raise ValueError("Görüntü boyutları uyuşmuyor.")
    res = evaluate_image(craters_to_pixels(ref_record), craters_to_pixels(pred_record), **kwargs)
    return {"image_id": ref_record["image_id"], "geometry_source": pred_record["geometry_source"], **res}


# ---------------------------------------------------------------------------
# Koşul düzeyi özet
# ---------------------------------------------------------------------------

def summarize(image_metrics: pd.DataFrame | Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Görüntü düzeyi sonuçlardan koşul düzeyi özet.

    ``micro_*`` değerleri TP/FP/FN toplamlarından, ``macro_f1`` görüntü F1
    ortalamasından hesaplanır. Dışlanan (``included=False``) satırlar atlanır.
    TP/FP/FN'si tanımsız (NaN) satırlar (ör. sayım sorusu) mikro toplamlara
    girmez; hiç tanımlı satır yoksa ``micro_*`` NaN olur. Aksi hâlde NaN'lar
    0 toplanır ve boş küme kuralı yanlışlıkla 1,0 verir. Boş girdi de bu
    nedenle ``micro_*`` = NaN verir (eskiden 1,0).
    """
    df = pd.DataFrame(image_metrics)
    n_total = len(df)
    n_parse_failed = int(df["parse_failed"].sum()) if n_total else 0
    df = df[df["included"]] if n_total else df
    matched = df[df[["tp", "fp", "fn"]].notna().all(axis=1)] if len(df) else df
    if len(matched):
        tp, fp, fn = (int(matched[c].sum()) for c in ("tp", "fp", "fn"))
        micro_p, micro_r, micro_f1 = precision_recall_f1(tp, tp + fp, tp + fn)
    else:
        micro_p = micro_r = micro_f1 = NAN
    hall_any = df["hallucination_any"].dropna() if len(df) else pd.Series(dtype=object)
    return {
        "n_images": n_total,
        "n_included": len(df),
        "n_parse_failed": n_parse_failed,
        "parse_failure_rate": n_parse_failed / n_total if n_total else NAN,
        "count_mae": count_mae(df["count_abs_error"]) if len(df) else NAN,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
        "macro_f1": float(np.nanmean(df["f1"])) if len(df) and df["f1"].notna().any() else NAN,
        "radius_rel_error_mean": float(np.nanmean(df["radius_rel_error_mean"])) if len(df) and df["radius_rel_error_mean"].notna().any() else NAN,
        "hallucination_rate_pooled": pooled_hallucination_rate(df["n_hallucinated"], df["n_pred"]) if len(df) else NAN,
        "hallucination_any_share": float(hall_any.astype(bool).mean()) if len(hall_any) else NAN,
        "copy_rate_mean": float(np.nanmean(df["copy_rate"])) if len(df) and df["copy_rate"].notna().any() else NAN,
    }


def evaluate_many(
    rows: Iterable[Mapping[str, Any]],
    fn: Callable[..., dict[str, Any]] = evaluate_image,
) -> pd.DataFrame:
    """``rows`` içindeki her sözlüğü ``fn(**row)`` ile değerlendirir.

    ``image_id``, ``run_id``, ``condition``, ``geometry_source`` gibi kimlik
    alanları çıktıya aynen kopyalanır.
    """
    id_keys = ("run_id", "image_id", "condition", "geometry_source", "question_type")
    out = []
    for row in rows:
        ids = {k: row[k] for k in id_keys if k in row}
        kwargs = {k: v for k, v in row.items() if k not in id_keys}
        out.append({**ids, **fn(**kwargs)})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Alt gruplar (D28, karar K4)
# ---------------------------------------------------------------------------

def crater_subgroups(ref_px: np.ndarray, small_range: tuple[float, float] = SMALL_DIAMETER_PX) -> dict[str, np.ndarray]:
    """Referans kraterleri için alt grup maskeleri.

    * ``small``: çap ``small_range`` aralığında (uçlar dahil).
    * ``overlapping``: başka bir referans daireyle kesişen (merkez uzaklığı < r1 + r2).
    """
    ref = _as_circles(ref_px)
    d = 2 * ref[:, 2]
    small = (d >= small_range[0]) & (d <= small_range[1])
    if len(ref) > 1:
        dist = np.hypot(ref[:, None, 0] - ref[None, :, 0], ref[:, None, 1] - ref[None, :, 1])
        touch = dist < (ref[:, None, 2] + ref[None, :, 2])
        np.fill_diagonal(touch, False)
        overlapping = touch.any(axis=1)
    else:
        overlapping = np.zeros(len(ref), dtype=bool)
    return {"small": small, "large": ~small, "overlapping": overlapping, "isolated": ~overlapping}


def subgroup_recall_counts(ref_px: np.ndarray, pred_px: np.ndarray | None, method: str = "iou", **kw: Any) -> dict[str, int]:
    """Her alt grup için referans sayısı ve eşleşen (bulunan) referans sayısı.

    Dönüş: ``{"n_small": .., "tp_small": .., "n_overlapping": .., ...}``.
    Alt grup recall'u = toplam tp / toplam n (görüntüler havuzlanarak).
    """
    ref = _as_circles(ref_px)
    pred = np.zeros((0, 3)) if pred_px is None or np.size(pred_px) == 0 else np.atleast_2d(np.asarray(pred_px, float))
    if method in ("iou", "soft") and pred.shape[1] < 3:
        method = "center"
    m = _match(pred, ref, method, **kw)
    found = np.zeros(len(ref), dtype=bool)
    for _, ri in m.pairs:
        found[ri] = True
    out: dict[str, int] = {}
    for name, mask in crater_subgroups(ref).items():
        out[f"n_{name}"] = int(mask.sum())
        out[f"tp_{name}"] = int((mask & found).sum())
    return out
