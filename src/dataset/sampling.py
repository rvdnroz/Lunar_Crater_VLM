"""Katmanlı örnekleme ve pilot/test ayrımı (D04, D05, D11).

Akış:
1. Aday havuzu için katman değişkenlerini hesapla (yoğunluk vekili, aydınlatma).
2. ``quantile_strata`` ile değişkenleri düşük/orta/yüksek katmanlara böl.
3. ``split_pilot_test`` ile ayrık 10 pilot ve 150 test görüntüsü seç.
4. ``select_blind_repeat`` ile test kümesinden en az 30 kör tekrar görüntüsü seç.

Etiketlemeden önce gerçek krater sayısı bilinmediği için yoğunluk katmanı bir
vekil değişkenle (LUCID metadata'sı, açıklama metni ya da Ö2'nin ön Hough aday
sayısı) belirlenir; hangi vekilin kullanıldığı manifest notlarına yazılmalıdır.
Tüm rastgele seçimler sabit tohumla yeniden üretilebilir.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

DEFAULT_SEED = 2209
STRATUM_LABELS = ("low", "medium", "high")


def illumination_features(image: np.ndarray, dark_threshold: int = 40) -> dict[str, float]:
    """Gri görüntüden basit aydınlatma göstergeleri.

    ``mean`` ortalama parlaklık, ``contrast`` standart sapma, ``shadow_fraction``
    eşik altındaki (gölge) piksel oranı. Güneş açısı metadata'sı varsa o tercih edilir.
    """
    img = np.asarray(image, dtype=float)
    if img.ndim == 3:
        img = img.mean(axis=2)
    return {
        "mean": float(img.mean()),
        "contrast": float(img.std()),
        "shadow_fraction": float((img < dark_threshold).mean()),
    }


def quantile_strata(values: Sequence[float], labels: Sequence[str] = STRATUM_LABELS) -> pd.Series:
    """Değerleri eşit frekanslı (kantil) katmanlara ayırır.

    Tekrarlanan değerler nedeniyle kantil sınırları çakışırsa sıralamaya göre
    bölünür; böylece her katman yaklaşık eşit boyutta kalır.
    """
    s = pd.Series(values, dtype=float)
    if s.isna().any():
        raise ValueError("Katman değişkeninde eksik değer var.")
    ranks = s.rank(method="first")
    return pd.qcut(ranks, q=len(labels), labels=list(labels)).astype(str)


def _allocate(sizes: pd.Series, n: int) -> pd.Series:
    """Orantılı dağıtım (en büyük kalan yöntemi); katman kapasitesini aşmaz."""
    total = sizes.sum()
    if n > total:
        raise ValueError(f"İstenen örnek ({n}) havuzdan ({total}) büyük.")
    quota = sizes / total * n
    alloc = np.floor(quota).astype(int)
    remainder = (quota - alloc).sort_values(ascending=False, kind="stable")
    for key in remainder.index:
        if alloc.sum() >= n:
            break
        if alloc[key] < sizes[key]:
            alloc[key] += 1
    # Hâlâ eksikse kapasitesi olan katmanlara sırayla ekle.
    for key in sizes.sort_values(ascending=False, kind="stable").index:
        while alloc.sum() < n and alloc[key] < sizes[key]:
            alloc[key] += 1
    return alloc


def stratified_sample(
    df: pd.DataFrame,
    n: int,
    strata_cols: Sequence[str],
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Katmanlara orantılı, tekrarsız ve yeniden üretilebilir örnek seçer."""
    if n == 0:
        return df.iloc[0:0]
    key = df[list(strata_cols)].astype(str).agg("|".join, axis=1)
    sizes = key.value_counts().sort_index()
    alloc = _allocate(sizes, n)
    rng = np.random.default_rng(seed)
    picks = []
    for stratum in sorted(alloc.index):
        k = int(alloc[stratum])
        if k == 0:
            continue
        idx = df.index[key == stratum].to_numpy()
        picks.extend(rng.choice(idx, size=k, replace=False).tolist())
    return df.loc[sorted(picks)]


def split_pilot_test(
    df: pd.DataFrame,
    n_pilot: int = 10,
    n_test: int = 150,
    strata_cols: Sequence[str] = ("density_stratum", "illumination_stratum"),
    seed: int = DEFAULT_SEED,
    id_col: str = "image_id",
) -> pd.DataFrame:
    """Havuza ``split`` sütunu ekler: ``pilot``, ``test`` veya ``unused``.

    Önce test kümesi seçilir, pilot kalan havuzdan seçilir; iki küme kesinlikle
    ayrıktır (P03: ayarlama görüntüleri nihai testten ayrı).
    """
    if df[id_col].duplicated().any():
        raise ValueError("Havuzda tekrarlanan image_id var.")
    out = df.copy()
    out["split"] = "unused"
    test = stratified_sample(out, n_test, strata_cols, seed)
    out.loc[test.index, "split"] = "test"
    remaining = out[out["split"] == "unused"]
    pilot = stratified_sample(remaining, n_pilot, strata_cols, seed + 1)
    out.loc[pilot.index, "split"] = "pilot"
    return out


def select_blind_repeat(test_ids: Sequence[str], n: int = 30, seed: int = DEFAULT_SEED) -> list[str]:
    """Kör tekrar etiketlemesi için test kümesinden rastgele ``n`` görüntü (D11).

    Sıralama da karıştırılır; etiketleyici ilk oturum sırasını hatırlamasın diye
    dönen sıra etiketleme sırası olarak kullanılabilir.
    """
    ids = sorted(set(test_ids))
    if n > len(ids):
        raise ValueError(f"Kör tekrar için {n} görüntü istendi, test kümesinde {len(ids)} var.")
    rng = np.random.default_rng(seed)
    return [ids[i] for i in rng.permutation(len(ids))[:n]]


def split_report(df: pd.DataFrame, strata_cols: Sequence[str] = ("density_stratum", "illumination_stratum")) -> pd.DataFrame:
    """Bölüm × katman sayım tablosu (manifest kontrolü için)."""
    return df.groupby(["split", *strata_cols]).size().unstack(fill_value=0)
