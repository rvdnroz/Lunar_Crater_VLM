import io

import pandas as pd
import pytest
from PIL import Image

from src.dataset import lucid
from src.dataset.lucid import build_pool, density_hint, extract_images, parse_image_path


def test_parse_image_path():
    m = parse_image_path("data/S33.900_W165.500/pancro/r02_c03.png")
    assert m["image_id"] == "S33.900_W165.500_r02_c03"
    assert m["tile_lat"] == -33.9 and m["tile_lon"] == -165.5
    assert (m["patch_row"], m["patch_col"]) == (2, 3)
    with pytest.raises(ValueError):
        parse_image_path("foo/bar.png")


@pytest.mark.parametrize(
    "text, hint",
    [
        ("Densely cratered highland terrain with overlapping craters.", "dense"),
        ("A broad, nearly featureless plain dominates the frame.", "sparse"),
        ("A medium crater sits near the center.", "neutral"),
        ("Heavily cratered rim next to a smooth mare plain.", "neutral"),
    ],
)
def test_density_hint(text, hint):
    assert density_hint(text) == hint


def _png(value):
    buf = io.BytesIO()
    Image.new("RGBA", (224, 224), (value, value, value, 255)).save(buf, "PNG")
    return buf.getvalue()


def test_build_pool_and_extract(tmp_path):
    ev = pd.DataFrame({
        "image": [{"bytes": _png(10), "path": None}],
        "image_path": ["data/N01.000_E02.000/pancro/r00_c00.png"],
        "fig_caption": ["Densely cratered highland."],
    })
    st = pd.DataFrame({
        "image": [{"bytes": _png(200), "path": None}, {"bytes": _png(10), "path": None}],
        "image_path": ["data/N01.000_E02.000/pancro/r00_c01.png", "data/S05.000_W03.000/pancro/r01_c00.png"],
        "conversations": [
            [{"from": "human", "value": "q"}, {"from": "gpt", "value": "A smooth mare plain."}],
            [{"from": "human", "value": "q"}, {"from": "gpt", "value": "Something."}],
        ],
    })
    ev.to_parquet(tmp_path / "evaluation-00000-of-00001.parquet")
    st.to_parquet(tmp_path / "stage2_qa-00000-of-00001.parquet")

    pool = build_pool(tmp_path)
    assert len(pool) == 3
    p = pool.set_index("image_id")
    assert p.loc["N01.000_E02.000_r00_c00", "seen_in_training"] == "no"
    assert p.loc["N01.000_E02.000_r00_c00", "density_hint"] == "dense"
    assert p.loc["N01.000_E02.000_r00_c01", "density_hint"] == "sparse"
    assert bool(p.loc["N01.000_E02.000_r00_c01", "shares_tile_with_unseen"])
    assert not bool(p.loc["S05.000_W03.000_r01_c00", "shares_tile_with_unseen"])
    assert p.loc["N01.000_E02.000_r00_c00", "width"] == 224

    out = extract_images(["S05.000_W03.000_r01_c00"], pool, tmp_path, tmp_path / "imgs")
    assert out[0].name == "S05.000_W03.000_r01_c00.png" and out[0].exists()


def test_duplicate_image_marked_seen(tmp_path):
    row = {"image": [{"bytes": _png(50), "path": None}], "image_path": ["data/N01.000_E02.000/pancro/r00_c00.png"]}
    pd.DataFrame({**row, "fig_caption": ["x"]}).to_parquet(tmp_path / "evaluation-00000-of-00001.parquet")
    pd.DataFrame({**row, "conversations": [[{"from": "gpt", "value": "y"}]]}).to_parquet(tmp_path / "stage2_qa-00000-of-00001.parquet")
    pool = build_pool(tmp_path)
    assert len(pool) == 1 and pool.loc[0, "seen_in_training"] == "yes"
    assert pool.loc[0, "configs"] == "evaluation;stage2_qa"


def _synthetic_pool(n_tiles=120, per_tile=3, seed=0):
    import numpy as np

    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_tiles):
        tile = f"N{t:02d}.000_E01.000"
        for k in range(per_tile):
            unseen = t < 10 and k == 0
            rows.append({
                "image_id": f"{tile}_r00_c{k:02d}", "tile_id": tile, "tile_lat": float(t), "tile_lon": 1.0,
                "patch_row": 0, "patch_col": k, "image_path": f"data/{tile}/pancro/r00_c{k:02d}.png",
                "configs": "evaluation" if unseen else "stage2_qa", "parquet_file": "x.parquet",
                "width": 224, "height": 224, "mode": "RGBA",
                "seen_in_training": "no" if unseen else "yes",
                "mean_intensity": 70.0, "contrast": 0.0 if (t == 50 and k == 1) else 20.0,
                "shadow_fraction": float(rng.uniform()),
                "density_hint": rng.choice(["dense", "neutral", "sparse"]),
                "shares_tile_with_unseen": t < 10 and k > 0, "license": "CC BY 4.0",
            })
    return pd.DataFrame(rows)


def test_select_sets_rules():
    from src.dataset.lucid import select_sets
    from src.dataset.loader import manifest_errors

    pool = _synthetic_pool()
    m, repeat_ids, info = select_sets(pool, n_seen=40, n_pilot=10, n_repeat=12, seed=1)
    test, pilot = m[m.split == "test"], m[m.split == "pilot"]
    assert (test.seen_in_training == "no").sum() == 10 and (test.seen_in_training == "yes").sum() == 40
    assert len(pilot) == 10 and (pilot.seen_in_training == "yes").all()
    assert test.tile_id.is_unique and not set(pilot.tile_id) & set(test.tile_id)
    seen_test = test[test.seen_in_training == "yes"]
    assert not seen_test.tile_id.isin([f"N{t:02d}.000_E01.000" for t in range(10)]).any()
    assert "N50.000_E01.000_r00_c01" not in set(m.image_id)  # boş görüntü
    assert set(repeat_ids) <= set(test.image_id) and m.blind_repeat.sum() == 12
    assert manifest_errors(m) == []
    m2, _, _ = select_sets(pool, n_seen=40, n_pilot=10, n_repeat=12, seed=1)
    assert m.equals(m2)
