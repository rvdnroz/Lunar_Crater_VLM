"""Dedektör geliştirme için etiketlenecek görüntüleri seçer (test/pilot karoları hariç)."""
from pathlib import Path
import pandas as pd
from src.dataset.lucid import extract_images, assign_strata

OUT = Path(__file__).resolve().parents[1] / "data" / "ek_veri"
SEED, N_PARTS, PER_PART = 2209, 2, 40

pool = pd.read_csv("data/metadata/candidate_pool.csv")
manifest = pd.read_csv("data/metadata/dataset_manifest.csv")
pool = pool[pool.parquet_file.str.startswith("stage2_qa")]
pool = pool[~pool.tile_id.isin(set(manifest.tile_id)) & (pool.contrast > 1.0)]
pool, _ = assign_strata(pool.copy())
# katman dengeli, her karodan en fazla bir görüntü
pool = pool.sample(frac=1, random_state=SEED).drop_duplicates("tile_id")
groups = [g for _, g in pool.groupby(["density_stratum", "illumination_stratum"])]
order = pd.concat([g.reset_index(drop=True) for g in groups]).sort_index(kind="stable")
sel = order.head(N_PARTS * PER_PART).reset_index(drop=True)
sel["parca"] = sel.index // PER_PART + 1
assert not set(sel.tile_id) & set(manifest.tile_id)
for part, g in sel.groupby("parca"):
    extract_images(list(g.image_id), pool, out_dir=OUT / f"parca_{part}")
sel[["image_id", "tile_id", "image_path", "parquet_file", "density_stratum", "illumination_stratum", "parca"]].to_csv(OUT / "secim_listesi.csv", index=False)
print(len(sel), sel.groupby(["density_stratum", "illumination_stratum"]).size().to_dict())
