"""Görüntü ve metadata yükleme (D02, D06).

Tüm modüller görüntüleri bu dosyadaki ``load_image`` ile okur (V01: "ortak
görüntü okuyucusu"). LUCID'in kesin klasör/metadata yapısı D02'de
doğrulanacağından buradaki fonksiyonlar kaynaktan bağımsız tutulmuştur.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from PIL import Image

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

# dataset_manifest.csv sütunları (D06).
MANIFEST_COLUMNS = (
    "image_id",          # benzersiz kimlik, ör. lunar_0001
    "file_path",         # proje köküne göre göreli yol
    "source_id",         # LUCID içindeki orijinal kimlik/dosya adı
    "width",
    "height",
    "split",             # pilot | development | validation | test | unused
    "density_stratum",   # low | medium | high
    "illumination_stratum",  # low | medium | high (D04)
    "seen_in_training",  # yes | no | unknown (D03)
    "license",
    "notes",
)
SPLITS = ("pilot", "development", "validation", "test", "unused")
TRAINING_FLAGS = ("yes", "no", "unknown")


def load_image(path: str | Path, mode: str = "L") -> np.ndarray:
    """Görüntüyü numpy dizisi olarak okur. Varsayılan gri tonlama (``"L"``).

    Dönen dizi (H, W) veya (H, W, C) şeklindedir; orijin sol üst köşedir.
    """
    with Image.open(path) as img:
        return np.asarray(img.convert(mode))


def image_size(path: str | Path) -> tuple[int, int]:
    """Görüntüyü belleğe açmadan (genişlik, yükseklik) döndürür."""
    with Image.open(path) as img:
        return img.size


def scan_images(directory: str | Path, recursive: bool = True) -> list[Path]:
    """Klasördeki görüntü dosyalarını sıralı liste olarak döndürür."""
    directory = Path(directory)
    it = directory.rglob("*") if recursive else directory.glob("*")
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def load_manifest(path: str | Path) -> pd.DataFrame:
    """``dataset_manifest.csv`` dosyasını okur ve doğrular."""
    df = pd.read_csv(path, dtype={"image_id": str, "source_id": str, "notes": str})
    errors = manifest_errors(df)
    if errors:
        raise ValueError("Manifest geçersiz:\n- " + "\n- ".join(errors))
    return df


def manifest_errors(df: pd.DataFrame, root: str | Path | None = None) -> list[str]:
    """Manifest tablosundaki sorunları listeler. ``root`` verilirse dosya varlığı ve boyutlar da denetlenir."""
    errs: list[str] = []
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        return [f"eksik sütun(lar): {missing}"]
    if df["image_id"].isna().any():
        errs.append("boş image_id var")
    dup = df.loc[df["image_id"].duplicated(), "image_id"].tolist()
    if dup:
        errs.append(f"tekrarlanan image_id: {dup}")
    bad_split = sorted(set(df["split"].dropna()) - set(SPLITS))
    if bad_split or df["split"].isna().any():
        errs.append(f"geçersiz split değeri: {bad_split or 'boş'}")
    bad_seen = sorted(set(df["seen_in_training"].dropna()) - set(TRAINING_FLAGS))
    if bad_seen or df["seen_in_training"].isna().any():
        errs.append(f"geçersiz seen_in_training değeri: {bad_seen or 'boş'}")
    for col in ("width", "height"):
        if (pd.to_numeric(df[col], errors="coerce").fillna(0) <= 0).any():
            errs.append(f"{col} pozitif olmalı")
    if df["source_id"].dropna().duplicated().any():
        errs.append("aynı kaynak görüntü birden fazla kez listelenmiş")
    if root is not None and not any(e.startswith(("width", "height")) for e in errs):
        root = Path(root)
        for row in df.itertuples():
            p = root / row.file_path
            if not p.exists():
                errs.append(f"{row.image_id}: dosya yok ({p})")
                continue
            if image_size(p) != (int(row.width), int(row.height)):
                errs.append(f"{row.image_id}: manifest boyutu dosyayla uyuşmuyor")
    return errs


def iter_split(manifest: pd.DataFrame, split: str, root: str | Path = ".") -> Iterator[tuple[str, Path]]:
    """Belirtilen bölümdeki (image_id, tam yol) çiftlerini sırayla verir."""
    if split not in SPLITS:
        raise ValueError(f"split {SPLITS} içinden olmalı")
    root = Path(root)
    for row in manifest[manifest["split"] == split].sort_values("image_id").itertuples():
        yield row.image_id, root / row.file_path
