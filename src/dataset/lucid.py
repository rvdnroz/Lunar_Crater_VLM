"""LUCID veri setini indirme ve aday havuzu oluşturma (D01–D03, D06 hazırlığı).

Kaynak: https://huggingface.co/datasets/pcvlab/lucid (CC BY 4.0)

* ``evaluation`` (50 görüntü) → LLaVA-LE eğitiminde KULLANILMAMIŞ (``seen_in_training = no``)
* ``stage2_qa`` (~20K) ve ``stage1_captions`` (~96K) → eğitimde kullanılmış (``yes``)

Kullanım::

    python -m src.dataset.lucid download --configs evaluation stage2_qa
    python -m src.dataset.lucid pool --out data/metadata/candidate_pool.csv

Görüntüler parquet içinde saklanır; havuz oluşturulurken PNG'ye çıkarılmaz.
Seçilen görüntüler ``extract`` komutuyla ``data/images`` altına yazılır.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from PIL import Image

from .sampling import illumination_features

REPO = "pcvlab/lucid"
BASE_URL = f"https://huggingface.co/datasets/{REPO}"
API_TREE = f"https://huggingface.co/api/datasets/{REPO}/tree/main/data"
RAW_DIR = Path("data/raw/lucid")
LICENSE = "CC BY 4.0"
SEEN = {"evaluation": "no", "stage2_qa": "yes", "stage1_captions": "yes"}
USER_AGENT = "lunar-crater-vlm-data-prep"

_PATH_RE = re.compile(r"data/(?P<tile>[NS]\d+\.\d+_[EW]\d+\.\d+)/pancro/(?P<patch>r\d+_c\d+)\.png$")
_TILE_RE = re.compile(r"(?P<ns>[NS])(?P<lat>\d+\.\d+)_(?P<ew>[EW])(?P<lon>\d+\.\d+)")

# Açıklama metninden krater yoğunluğu vekili (D04). Etiketlemeden önce gerçek
# sayım olmadığından kaba bir ipucudur; manifest notunda belirtilmelidir.
_DENSE = re.compile(
    r"dense(ly)?\s+crater|heavily\s+crater|numerous\s+(small\s+)?crater|saturated|"
    r"abundant\s+crater|many\s+(small\s+)?crater|crowded|overlapping\s+crater",
    re.I,
)
_SPARSE = re.compile(
    r"sparse(ly)?\s+crater|few\s+(small\s+)?crater|lightly\s+crater|isolated\s+crater|"
    r"nearly\s+featureless|smooth\s+(mare\s+)?plain|scattered\s+small\s+crater|low\s+crater\s+density",
    re.I,
)


# ---------------------------------------------------------------------------
# İndirme
# ---------------------------------------------------------------------------

def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def remote_files(config: str) -> list[dict]:
    """Bir konfigürasyonun parquet dosyalarını (yol, boyut) listeler."""
    tree = json.loads(_get(API_TREE))
    return [f for f in tree if Path(f["path"]).name.startswith(f"{config}-") and f["path"].endswith(".parquet")]


def download(configs: list[str], dest: Path = RAW_DIR) -> list[Path]:
    """Parquet dosyalarını indirir; boyutu doğru olan mevcut dosyaları atlar."""
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for config in configs:
        for f in remote_files(config):
            out = dest / Path(f["path"]).name
            if out.exists() and out.stat().st_size == f["size"]:
                print(f"[atla] {out.name}")
                paths.append(out)
                continue
            print(f"[indir] {out.name} ({f['size'] / 1e6:.0f} MB)", flush=True)
            tmp = out.with_suffix(".part")
            req = urllib.request.Request(f"{BASE_URL}/resolve/main/{f['path']}", headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
                while chunk := r.read(1 << 20):
                    fh.write(chunk)
            if tmp.stat().st_size != f["size"]:
                raise IOError(f"{out.name}: boyut uyuşmuyor")
            tmp.replace(out)
            paths.append(out)
    return paths


# ---------------------------------------------------------------------------
# Kimlik ve metadata
# ---------------------------------------------------------------------------

def parse_image_path(image_path: str) -> dict:
    """``data/N01.500_E03.500/pancro/r00_c00.png`` → kimlik, enlem/boylam, satır/sütun."""
    m = _PATH_RE.search(image_path)
    if not m:
        raise ValueError(f"Beklenmeyen image_path: {image_path}")
    tile, patch = m["tile"], m["patch"]
    t = _TILE_RE.fullmatch(tile)
    lat = float(t["lat"]) * (1 if t["ns"] == "N" else -1)
    lon = float(t["lon"]) * (1 if t["ew"] == "E" else -1)
    row, col = (int(x[1:]) for x in patch.split("_"))
    return {"image_id": f"{tile}_{patch}", "tile_id": tile, "tile_lat": lat, "tile_lon": lon, "patch_row": row, "patch_col": col}


def density_hint(text: str) -> str:
    """Açıklama metninden ``dense`` / ``sparse`` / ``neutral`` ipucu."""
    d, s = bool(_DENSE.search(text)), bool(_SPARSE.search(text))
    if d and not s:
        return "dense"
    if s and not d:
        return "sparse"
    return "neutral"


def _text_of(row: pd.Series, config: str) -> str:
    if config == "evaluation":
        return str(row.get("fig_caption", ""))
    conv = row.get("conversations")
    if conv is None:
        return ""
    return " ".join(str(t.get("value", "")) for t in conv if t.get("from") == "gpt")


def iter_rows(parquet: Path, config: str, columns: list[str]) -> Iterator[pd.Series]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet)
    for batch in pf.iter_batches(batch_size=512, columns=columns):
        for _, row in batch.to_pandas().iterrows():
            yield row


def build_pool(dest: Path = RAW_DIR, configs: tuple[str, ...] = ("evaluation", "stage2_qa", "stage1_captions")) -> pd.DataFrame:
    """İndirilmiş parquet dosyalarından görüntü başına bir satırlık aday havuzu üretir.

    Aynı görüntü birden fazla konfigürasyonda geçerse ``seen_in_training`` en
    kötümser değeri (``yes``) alır ve ``configs`` sütununda tüm kaynaklar listelenir.
    """
    records: dict[str, dict] = {}
    for config in configs:
        files = sorted(dest.glob(f"{config}-*.parquet"))
        if not files:
            continue
        text_col = "fig_caption" if config == "evaluation" else "conversations"
        for f in files:
            for row in iter_rows(f, config, ["image", "image_path", text_col]):
                meta = parse_image_path(row["image_path"])
                iid = meta["image_id"]
                text = _text_of(row, config)
                if iid in records:
                    rec = records[iid]
                    rec["configs"] = ";".join(sorted(set(rec["configs"].split(";")) | {config}))
                    if SEEN[config] == "yes":
                        rec["seen_in_training"] = "yes"
                    rec["_text"] += " " + text
                    continue
                img = Image.open(io.BytesIO(row["image"]["bytes"]))
                gray = np.asarray(img.convert("L"))
                feats = illumination_features(gray)
                records[iid] = {
                    **meta,
                    "image_path": row["image_path"],
                    "configs": config,
                    "parquet_file": f.name,
                    "width": img.size[0],
                    "height": img.size[1],
                    "mode": img.mode,
                    "seen_in_training": SEEN[config],
                    "mean_intensity": feats["mean"],
                    "contrast": feats["contrast"],
                    "shadow_fraction": feats["shadow_fraction"],
                    "_text": text,
                }
            print(f"[havuz] {f.name}: toplam {len(records)} görüntü", flush=True)
    df = pd.DataFrame(records.values())
    if df.empty:
        return df
    df["density_hint"] = df["_text"].map(density_hint)
    df = df.drop(columns="_text")
    # Görülmemiş görüntülerle aynı LROC karesinden gelen eğitim görüntüleri (uzamsal yakınlık).
    unseen_tiles = set(df.loc[df["seen_in_training"] == "no", "tile_id"])
    df["shares_tile_with_unseen"] = df["tile_id"].isin(unseen_tiles) & (df["seen_in_training"] == "yes")
    df["license"] = LICENSE
    return df.sort_values("image_id").reset_index(drop=True)


def extract_images(image_ids: list[str], pool: pd.DataFrame, dest: Path = RAW_DIR, out_dir: Path = Path("data/images")) -> list[Path]:
    """Seçilen görüntüleri parquet'ten orijinal PNG baytlarıyla çıkarır."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = pool.set_index("image_id").loc[image_ids]
    written = []
    for pfile, grp in wanted.groupby("parquet_file"):
        config = pfile.split("-")[0]
        need = set(grp["image_path"])
        for row in iter_rows(dest / pfile, config, ["image", "image_path"]):
            if row["image_path"] in need:
                iid = parse_image_path(row["image_path"])["image_id"]
                p = out_dir / f"{iid}.png"
                p.write_bytes(row["image"]["bytes"])
                written.append(p)
                need.discard(row["image_path"])
        if need:
            raise FileNotFoundError(f"{pfile}: bulunamayan görüntüler {sorted(need)[:5]}")
    return written


# ---------------------------------------------------------------------------
# Test / pilot seçimi (D04, D05, D06, D11)
# ---------------------------------------------------------------------------

BLANK_CONTRAST = 1.0  # bu standart sapmanın altındaki görüntüler veri içermiyor kabul edilir
DENSITY_MAP = {"sparse": "low", "neutral": "medium", "dense": "high"}
STRATA = ("density_stratum", "illumination_stratum")


def assign_strata(pool: pd.DataFrame) -> tuple[pd.DataFrame, list[float]]:
    """Yoğunluk ve aydınlatma katmanlarını ekler.

    * Yoğunluk: açıklama ipucu (sparse/neutral/dense → low/medium/high).
    * Aydınlatma: gölge oranının havuz genelindeki üçte birlik dilimleri.
      Gölge oranı yüksek → aydınlatma ``low``. Kesim noktaları tüm uygun havuzdan
      hesaplanır; görülmüş ve görülmemiş görüntülere aynı sınırlar uygulanır.
    """
    df = pool.copy()
    df["density_stratum"] = df["density_hint"].map(DENSITY_MAP)
    q = df["shadow_fraction"].quantile([1 / 3, 2 / 3]).tolist()
    bins = [-np.inf, q[0], q[1], np.inf]
    df["illumination_stratum"] = pd.cut(df["shadow_fraction"], bins, labels=["high", "medium", "low"]).astype(str)
    return df, q


def select_sets(
    pool: pd.DataFrame,
    n_seen: int = 100,
    n_pilot: int = 10,
    n_repeat: int = 30,
    seed: int = 2209,
) -> tuple[pd.DataFrame, list[str], dict]:
    """Araştırma önerisi §2.2'ye göre test ve pilot kümelerini seçer.

    * Test = tüm görülmemiş (evaluation) görüntüler + katmanlı ``n_seen`` görülmüş görüntü.
    * Görülmüş adaylardan boş görüntüler ve görülmemişlerle aynı LROC karesini
      paylaşanlar çıkarılır; uzamsal bağımsızlık için kare başına en fazla bir görüntü alınır.
    * Pilot, test karelerinden farklı karelerden seçilir (P03).
    * Kör tekrar listesi test kümesinden rastgele ``n_repeat`` görüntüdür.
    """
    from .sampling import select_blind_repeat, stratified_sample

    eligible = pool[pool["contrast"] >= BLANK_CONTRAST]
    df, cuts = assign_strata(eligible)
    unseen = df[df["seen_in_training"] == "no"]
    seen = df[(df["seen_in_training"] == "yes") & ~df["shares_tile_with_unseen"].astype(bool)]
    one_per_tile = seen.sample(frac=1, random_state=seed).drop_duplicates("tile_id")

    test_seen = stratified_sample(one_per_tile, n_seen, STRATA, seed)
    rest = one_per_tile.drop(test_seen.index)
    pilot = stratified_sample(rest, n_pilot, STRATA, seed + 1)

    test = pd.concat([unseen, test_seen])
    test_ids = sorted(test["image_id"])
    repeat_ids = select_blind_repeat(test_ids, n_repeat, seed + 2)

    rows = []
    for split, part in (("test", test), ("pilot", pilot)):
        folder = "data/images" if split == "test" else "data/pilot"
        for r in part.itertuples():
            note = "LUCID evaluation (LLaVA-LE eğitimi dışı)" if r.seen_in_training == "no" else "LUCID stage2_qa (LLaVA-LE eğitiminde kullanıldı)"
            rows.append({
                "image_id": r.image_id,
                "file_path": f"{folder}/{r.image_id}.png",
                "source_id": r.image_path,
                "width": r.width,
                "height": r.height,
                "split": split,
                "density_stratum": r.density_stratum,
                "illumination_stratum": r.illumination_stratum,
                "seen_in_training": r.seen_in_training,
                "license": r.license,
                "notes": note,
                "tile_id": r.tile_id,
                "tile_lat": r.tile_lat,
                "tile_lon": r.tile_lon,
                "patch_row": r.patch_row,
                "patch_col": r.patch_col,
                "density_hint": r.density_hint,
                "shadow_fraction": r.shadow_fraction,
                "mean_intensity": r.mean_intensity,
                "contrast": r.contrast,
                "blind_repeat": r.image_id in set(repeat_ids),
            })
    manifest = pd.DataFrame(rows).sort_values(["split", "image_id"]).reset_index(drop=True)
    info = {
        "seed": seed,
        "source": f"{BASE_URL} ({LICENSE})",
        "pool_size": int(len(pool)),
        "excluded_blank": int((pool["contrast"] < BLANK_CONTRAST).sum()),
        "excluded_shares_tile_with_unseen": int(df["shares_tile_with_unseen"].astype(bool).sum()),
        "seen_candidates_one_per_tile": int(len(one_per_tile)),
        "illumination_shadow_cutpoints": cuts,
        "density_map": DENSITY_MAP,
        "n_test_unseen": int(len(unseen)),
        "n_test_seen": int(len(test_seen)),
        "n_pilot": int(len(pilot)),
        "n_blind_repeat": len(repeat_ids),
    }
    return manifest, repeat_ids, info


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--configs", nargs="+", default=["evaluation", "stage2_qa"], choices=list(SEEN))
    d.add_argument("--dest", type=Path, default=RAW_DIR)
    p = sub.add_parser("pool")
    p.add_argument("--dest", type=Path, default=RAW_DIR)
    p.add_argument("--out", type=Path, default=Path("data/metadata/candidate_pool.csv"))
    e = sub.add_parser("extract", help="Seçili görüntüleri yeniden örnekleme yapmadan çıkar")
    e.add_argument("--selection", type=Path, required=True, help="image_id, image_path ve parquet_file sütunlu CSV")
    e.add_argument("--dest", type=Path, default=RAW_DIR)
    e.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("select", help="Test/pilot seçimi, manifest ve PNG çıkarımı")
    s.add_argument("--pool", type=Path, default=Path("data/metadata/candidate_pool.csv"))
    s.add_argument("--dest", type=Path, default=RAW_DIR)
    s.add_argument("--meta-dir", type=Path, default=Path("data/metadata"))
    s.add_argument("--seed", type=int, default=2209)
    s.add_argument("--force", action="store_true", help="Var olan manifestin üzerine yaz")
    args = ap.parse_args(argv)
    if args.cmd == "download":
        download(args.configs, args.dest)
    elif args.cmd == "extract":
        selection = pd.read_csv(args.selection, dtype={"image_id": str})
        if selection.empty or selection["image_id"].duplicated().any():
            ap.error("Seçim boş veya yinelenen görüntü kimlikleri içeriyor.")
        missing = [name for name in selection["parquet_file"].unique() if not (args.dest / name).is_file()]
        if missing:
            ap.error(f"Eksik parquet dosyaları: {', '.join(missing)}")
        written = extract_images(selection["image_id"].tolist(), selection, args.dest, args.out)
        print(f"{len(written)} görüntü -> {args.out}")
    elif args.cmd == "select":
        out = args.meta_dir / "dataset_manifest.csv"
        if out.exists() and not args.force:
            raise SystemExit(f"{out} zaten var. Seçim sabitlenmiş olabilir (P03); yeniden seçmek için --force.")
        pool = pd.read_csv(args.pool)
        manifest, repeat_ids, info = select_sets(pool, seed=args.seed)
        for split, folder in (("test", Path("data/images")), ("pilot", Path("data/pilot"))):
            ids = manifest.loc[manifest["split"] == split, "image_id"].tolist()
            extract_images(ids, pool, args.dest, folder)
        args.meta_dir.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(out, index=False)
        (args.meta_dir / "blind_repeat_ids.txt").write_text("\n".join(repeat_ids) + "\n", encoding="utf-8")
        (args.meta_dir / "selection_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        df = build_pool(args.dest)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"{len(df)} satır -> {args.out}")


if __name__ == "__main__":  # pragma: no cover
    main(sys.argv[1:])
