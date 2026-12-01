"""İstatistiksel testler ve güven aralıkları (D24–D28).

* Görüntü düzeyinde eşleştirilmiş Wilcoxon işaretli sıra testi + rank-biserial r.
* İkili halüsinasyon göstergesi için kesin (binom) McNemar testi.
* Dokuz doğrulayıcı test için Holm düzeltmesi (α = 0,05).
* Görüntü düzeyinde bootstrap ile %95 güven aralıkları (varsayılan 1.000 örnek).

Girdi olarak ``metrics.evaluate_many`` çıktısındaki görüntü düzeyi tablo beklenir:
en az ``image_id``, ``arm`` (aşağıya bakın) ve metrik sütunları.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
N_BOOTSTRAP = 1000
DEFAULT_SEED = 2209


# ---------------------------------------------------------------------------
# Eşleştirilmiş testler
# ---------------------------------------------------------------------------

def _paired_arrays(a: Sequence[float], b: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("Eşleştirilmiş diziler aynı uzunlukta olmalı.")
    keep = ~(np.isnan(a) | np.isnan(b))
    return a[keep], b[keep]


def wilcoxon_paired(a: Sequence[float], b: Sequence[float], alternative: str = "two-sided") -> dict[str, Any]:
    """a ile b arasındaki eşleştirilmiş Wilcoxon testi (fark = a − b).

    NaN içeren çiftler atılır; sıfır farklar Wilcoxon kuralıyla dışlanır.
    Etki büyüklüğü: eşleştirilmiş rank-biserial korelasyon
    ``r = (W+ − W−) / (W+ + W−)`` (−1 … 1; pozitif → a > b).
    """
    a, b = _paired_arrays(a, b)
    d = a - b
    nz = d[d != 0]
    res: dict[str, Any] = {
        "test": "wilcoxon",
        "n_pairs": int(len(d)),
        "n_nonzero": int(len(nz)),
        "median_a": float(np.median(a)) if len(a) else np.nan,
        "median_b": float(np.median(b)) if len(b) else np.nan,
        "median_diff": float(np.median(d)) if len(d) else np.nan,
        "mean_diff": float(np.mean(d)) if len(d) else np.nan,
    }
    if len(nz) == 0:
        return {**res, "statistic": np.nan, "p_value": 1.0, "effect_size_rb": 0.0}
    ranks = stats.rankdata(np.abs(nz))
    w_pos, w_neg = ranks[nz > 0].sum(), ranks[nz < 0].sum()
    out = stats.wilcoxon(nz, zero_method="wilcox", alternative=alternative)
    return {
        **res,
        "statistic": float(out.statistic),
        "p_value": float(out.pvalue),
        "effect_size_rb": float((w_pos - w_neg) / (w_pos + w_neg)),
    }


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> dict[str, Any]:
    """İkili göstergeler için kesin McNemar testi.

    ``n01`` = a yanlış/b doğru, ``n10`` = a doğru/b yanlış (doğru = gösterge 1).
    Uyumsuz çift yoksa p = 1. Etki büyüklüğü: Haldane düzeltmeli odds oranı
    ``(n10 + 0,5) / (n01 + 0,5)`` ve oran farkı ``P(a) − P(b)``.
    """
    a_arr, b_arr = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    if a_arr.shape != b_arr.shape:
        raise ValueError("Eşleştirilmiş diziler aynı uzunlukta olmalı.")
    keep = np.array([x is not None and y is not None and not _isnan(x) and not _isnan(y) for x, y in zip(a_arr, b_arr)], dtype=bool)
    a_b = a_arr[keep].astype(bool) if keep.any() else np.zeros(0, bool)
    b_b = b_arr[keep].astype(bool) if keep.any() else np.zeros(0, bool)
    n10 = int(np.sum(a_b & ~b_b))
    n01 = int(np.sum(~a_b & b_b))
    n_disc = n10 + n01
    p = 1.0 if n_disc == 0 else float(stats.binomtest(n10, n_disc, 0.5).pvalue)
    return {
        "test": "mcnemar_exact",
        "n_pairs": int(len(a_b)),
        "n10": n10,
        "n01": n01,
        "p_value": p,
        "prop_a": float(a_b.mean()) if len(a_b) else np.nan,
        "prop_b": float(b_b.mean()) if len(b_b) else np.nan,
        "risk_difference": float(a_b.mean() - b_b.mean()) if len(a_b) else np.nan,
        "odds_ratio": (n10 + 0.5) / (n01 + 0.5),
    }


def _isnan(x: Any) -> bool:
    return isinstance(x, float) and np.isnan(x)


def holm_correction(p_values: Sequence[float], alpha: float = ALPHA) -> tuple[np.ndarray, np.ndarray]:
    """Holm–Bonferroni. (düzeltilmiş p değerleri, ret kararı) döndürür; giriş sırası korunur."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return p, np.zeros(0, bool)
    order = np.argsort(p, kind="stable")
    adj_sorted = np.maximum.accumulate((m - np.arange(m)) * p[order])
    adj = np.empty(m)
    adj[order] = np.minimum(adj_sorted, 1.0)
    return adj, adj <= alpha


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def bootstrap_ci(
    n_units: int,
    statistic: Callable[[np.ndarray], float],
    n_boot: int = N_BOOTSTRAP,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Görüntü düzeyinde yeniden örnekleme ile yüzdelik bootstrap güven aralığı.

    ``statistic`` yeniden örneklenmiş görüntü indekslerini alır ve bir sayı döndürür;
    böylece ortalama, mikro F1 veya iki koşul farkı aynı fonksiyonla hesaplanır.
    """
    if n_units <= 0:
        return {"estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_boot": 0}
    rng = np.random.default_rng(seed)
    point = float(statistic(np.arange(n_units)))
    boots = np.array([statistic(rng.integers(0, n_units, n_units)) for _ in range(n_boot)], dtype=float)
    boots = boots[~np.isnan(boots)]
    lo, hi = (1 - confidence) / 2, 1 - (1 - confidence) / 2
    if boots.size == 0:
        return {"estimate": point, "ci_low": np.nan, "ci_high": np.nan, "n_boot": 0}
    return {
        "estimate": point,
        "ci_low": float(np.quantile(boots, lo)),
        "ci_high": float(np.quantile(boots, hi)),
        "n_boot": int(boots.size),
    }


def bootstrap_mean_ci(values: Sequence[float], **kw: Any) -> dict[str, float]:
    """NaN'ları atarak ortalamanın bootstrap güven aralığı."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    return bootstrap_ci(len(v), lambda idx: float(v[idx].mean()), **kw)


def bootstrap_paired_diff_ci(a: Sequence[float], b: Sequence[float], **kw: Any) -> dict[str, float]:
    """Eşleştirilmiş ortalama fark (a − b) için bootstrap güven aralığı."""
    a, b = _paired_arrays(a, b)
    d = a - b
    return bootstrap_ci(len(d), lambda idx: float(d[idx].mean()), **kw)


def bootstrap_micro_f1_ci(tp: Sequence[int], n_pred: Sequence[int], n_ref: Sequence[int], **kw: Any) -> dict[str, float]:
    """Görüntüler yeniden örneklenerek mikro F1 güven aralığı."""
    tp, n_pred, n_ref = (np.asarray(x, dtype=float) for x in (tp, n_pred, n_ref))

    def f1(idx: np.ndarray) -> float:
        denom = n_pred[idx].sum() + n_ref[idx].sum()
        return 1.0 if denom == 0 else float(2 * tp[idx].sum() / denom)

    return bootstrap_ci(len(tp), f1, **kw)


# ---------------------------------------------------------------------------
# Doğrulayıcı test planı (PROJECT_PLAN §6)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PlannedTest:
    test_id: str
    hypothesis: str
    arm_a: str
    arm_b: str
    metric: str
    test: str  # "wilcoxon" | "mcnemar"


# "arm" = koşul + geometri kaynağı, örn. "B2-hough". B0 geometrisizdir.
CONFIRMATORY_TESTS: tuple[PlannedTest, ...] = (
    PlannedTest("H1a", "H1", "B2-hough", "B0", "count_abs_error", "wilcoxon"),
    PlannedTest("H1b", "H1", "B2-hough", "B0", "f1", "wilcoxon"),
    PlannedTest("H1c", "H1", "B3-hough", "B0", "count_abs_error", "wilcoxon"),
    PlannedTest("H1d", "H1", "B3-hough", "B0", "f1", "wilcoxon"),
    PlannedTest("H2a", "H2", "B2-hough", "B0", "hallucination_any", "mcnemar"),
    PlannedTest("H2b", "H2", "B3-hough", "B0", "hallucination_any", "mcnemar"),
    PlannedTest("H3a", "H3", "B3-oracle", "B3-hough", "count_abs_error", "wilcoxon"),
    PlannedTest("H3b", "H3", "B3-oracle", "B3-corrupted", "count_abs_error", "wilcoxon"),
    PlannedTest("H3c", "H3", "B3-hough", "B3-corrupted", "count_abs_error", "wilcoxon"),
)


def make_arm(condition: str, geometry_source: str | None) -> str:
    """Koşul ve geometri kaynağından analiz kolu adı üretir (``B3-hough``, ``B0``)."""
    if geometry_source in (None, "", "none") or (isinstance(geometry_source, float) and np.isnan(geometry_source)):
        return condition
    return f"{condition}-{geometry_source}"


def paired_columns(df: pd.DataFrame, arm_a: str, arm_b: str, metric: str) -> pd.DataFrame:
    """İki kolu ``image_id`` üzerinden hizalar; yalnızca ortak görüntüler kalır."""
    sub = df[df["arm"].isin([arm_a, arm_b])]
    if sub.duplicated(["arm", "image_id"]).any():
        raise ValueError("Aynı kol ve görüntü için birden fazla satır var; önce soru türüne göre süzün.")
    wide = sub.pivot(index="image_id", columns="arm", values=metric)
    missing = {arm_a, arm_b} - set(wide.columns)
    if missing:
        raise ValueError(f"Tabloda bulunmayan kol(lar): {sorted(missing)}")
    return wide[[arm_a, arm_b]].dropna()


def run_confirmatory_tests(
    df: pd.DataFrame,
    tests: Sequence[PlannedTest] = CONFIRMATORY_TESTS,
    alpha: float = ALPHA,
    n_boot: int = N_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Dokuz doğrulayıcı testi çalıştırır, Holm düzeltmesi ve bootstrap GA ekler.

    ``df``: görüntü düzeyi tablo; ``arm``, ``image_id`` ve test metrik sütunları.
    Sayım hatası ve F1 farklı soru türlerinden geldiğinden, çağıran taraf
    her metrik için ilgili soru türünün satırlarını içeren tabloyu vermelidir
    (ör. sayım hatası → ``count`` sorusu, F1 → ``location`` sorusu).
    """
    rows = []
    for t in tests:
        wide = paired_columns(df, t.arm_a, t.arm_b, t.metric)
        a, b = wide[t.arm_a].to_numpy(), wide[t.arm_b].to_numpy()
        if t.test == "wilcoxon":
            r = wilcoxon_paired(a.astype(float), b.astype(float))
            ci = bootstrap_paired_diff_ci(a.astype(float), b.astype(float), n_boot=n_boot, seed=seed)
            effect = r["effect_size_rb"]
        elif t.test == "mcnemar":
            r = mcnemar_exact(a, b)
            ci = bootstrap_paired_diff_ci(a.astype(float), b.astype(float), n_boot=n_boot, seed=seed)
            effect = r["risk_difference"]
        else:
            raise ValueError(f"Bilinmeyen test: {t.test}")
        rows.append({
            "test_id": t.test_id, "hypothesis": t.hypothesis, "arm_a": t.arm_a, "arm_b": t.arm_b,
            "metric": t.metric, "test": r["test"], "n_pairs": r["n_pairs"], "p_value": r["p_value"],
            "effect_size": effect, "diff_estimate": ci["estimate"],
            "diff_ci_low": ci["ci_low"], "diff_ci_high": ci["ci_high"],
        })
    out = pd.DataFrame(rows)
    out["p_holm"], out["reject_h0"] = holm_correction(out["p_value"].to_numpy(), alpha)
    return out


def subgroup_summary(df: pd.DataFrame, group_col: str, metrics: Sequence[str], arm_col: str = "arm") -> pd.DataFrame:
    """Keşfedici alt grup özeti (D28): kol × alt grup için ortalama ve n."""
    agg: Mapping[str, Any] = {m: "mean" for m in metrics}
    g = df.groupby([arm_col, group_col], dropna=False)
    return g.agg(agg).join(g.size().rename("n")).reset_index()
