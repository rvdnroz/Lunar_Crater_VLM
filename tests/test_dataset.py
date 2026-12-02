import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.dataset.annotation_utils import (
    SchemaError,
    annotation_agreement,
    build_geometry_record,
    craters_to_pixels,
    from_cvat_xml,
    from_labelme,
    geometry_record_errors,
    load_records,
    pooled_agreement,
    save_records,
)
from src.dataset.loader import MANIFEST_COLUMNS, image_size, iter_split, load_image, manifest_errors
from src.dataset.sampling import (
    illumination_features,
    quantile_strata,
    select_blind_repeat,
    split_pilot_test,
    stratified_sample,
)


# ---------------- annotation_utils ----------------

def test_record_roundtrip_non_square():
    rec = build_geometry_record("a", 200, 100, [(50, 25, 10)], "oracle")
    c = rec["craters"][0]
    assert (c["x"], c["y"], c["r"]) == (0.25, 0.25, 0.05)  # r = r_px / width
    assert c["edge_confidence"] is None
    np.testing.assert_allclose(craters_to_pixels(rec), [[50, 25, 10]])


def test_empty_record_valid():
    rec = build_geometry_record("a", 10, 10, [], "hough")
    assert rec["crater_count"] == 0 and geometry_record_errors(rec) == []


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.update(crater_count=5),
        lambda r: r.update(geometry_source="manual"),
        lambda r: r["craters"][0].update(r=-1),
        lambda r: r["craters"][0].update(x=1.5),
        lambda r: r["craters"].append(dict(r["craters"][0])),  # tekrar eden id + yanlış sayı
        lambda r: r.pop("width"),
        lambda r: r.update(width=True),
    ],
)
def test_schema_errors(mutate):
    rec = build_geometry_record("a", 100, 100, [(50, 50, 10)])
    mutate(rec)
    assert geometry_record_errors(rec)


def test_labelme_conversion():
    data = {
        "imagePath": "lunar_0007.png", "imageWidth": 100, "imageHeight": 80,
        "shapes": [
            {"label": "crater", "shape_type": "circle", "points": [[30, 40], [30, 50]]},
            {"label": "crater", "shape_type": "polygon", "points": [[0, 0], [1, 1], [2, 0]]},
            {"label": "other", "shape_type": "circle", "points": [[10, 10], [12, 10]]},
        ],
    }
    rec = from_labelme(data)
    assert rec["image_id"] == "lunar_0007" and rec["crater_count"] == 1
    np.testing.assert_allclose(craters_to_pixels(rec), [[30, 40, 10]])


def test_cvat_conversion(tmp_path):
    xml = """<annotations><image id="0" name="lunar_0001.png" width="100" height="100">
      <ellipse label="crater" cx="20" cy="30" rx="5" ry="5.2"/>
    </image></annotations>"""
    p = tmp_path / "a.xml"
    p.write_text(xml)
    recs = from_cvat_xml(p)
    assert recs[0]["image_id"] == "lunar_0001"
    np.testing.assert_allclose(craters_to_pixels(recs[0]), [[20, 30, 5.1]])
    p.write_text(xml.replace('ry="5.2"', 'ry="9"'))
    with pytest.raises(ValueError):
        from_cvat_xml(p)


def test_save_load_and_duplicates(tmp_path):
    recs = [build_geometry_record("a", 10, 10, [(5, 5, 2)]), build_geometry_record("b", 10, 10, [])]
    out = tmp_path / "ann.json"
    save_records(recs, out, annotator_session="primary")
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0" and payload["annotator_session"] == "primary"
    assert set(load_records(out)) == {"a", "b"}
    with pytest.raises(SchemaError):
        save_records(recs + [recs[0]], out)


def test_annotation_agreement():
    a = build_geometry_record("x", 100, 100, [(20, 20, 5), (60, 60, 8), (80, 20, 4)])
    b = build_geometry_record("x", 100, 100, [(20.5, 20, 5), (60, 61, 8)])
    res = annotation_agreement(a, b)
    assert res["matched"] == 2 and res["agreement"] == pytest.approx(0.8)
    assert pooled_agreement([res, res]) == pytest.approx(0.8)


# ---------------- loader ----------------

def _manifest(n=3, **over):
    df = pd.DataFrame({
        "image_id": [f"lunar_{i:04d}" for i in range(n)],
        "file_path": [f"img{i}.png" for i in range(n)],
        "source_id": [f"src{i}" for i in range(n)],
        "width": 8, "height": 6, "split": "test",
        "density_stratum": "low", "illumination_stratum": "low",
        "seen_in_training": "unknown", "license": "TBD", "notes": "",
    })
    for k, v in over.items():
        df[k] = v
    return df[list(MANIFEST_COLUMNS)]


def test_manifest_validation(tmp_path):
    for i in range(3):
        Image.new("L", (8, 6), color=i * 50).save(tmp_path / f"img{i}.png")
    df = _manifest()
    assert manifest_errors(df, tmp_path) == []
    assert manifest_errors(_manifest(split="train"))
    assert manifest_errors(_manifest(width=0))
    assert manifest_errors(_manifest(width=float("nan")), tmp_path)  # çökmemeli
    bad = df.copy()
    bad.loc[1, "image_id"] = bad.loc[0, "image_id"]
    assert manifest_errors(bad)
    assert manifest_errors(_manifest(width=9), tmp_path)  # dosya boyutu uyuşmuyor
    assert [i for i, _ in iter_split(df, "test", tmp_path)] == list(df["image_id"])


def test_load_image(tmp_path):
    p = tmp_path / "x.png"
    Image.new("RGB", (8, 6), color=(10, 20, 30)).save(p)
    assert load_image(p).shape == (6, 8)
    assert load_image(p, "RGB").shape == (6, 8, 3)
    assert image_size(p) == (8, 6)


# ---------------- sampling ----------------

def _pool(n=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"image_id": [f"img{i:04d}" for i in range(n)]})
    df["density_stratum"] = quantile_strata(rng.poisson(10, n))
    df["illumination_stratum"] = quantile_strata(rng.uniform(0, 1, n))
    return df


def test_quantile_strata_balanced_with_ties():
    s = quantile_strata([1] * 30)
    assert s.value_counts().tolist() == [10, 10, 10]


def test_split_disjoint_reproducible_and_stratified():
    pool = _pool()
    a = split_pilot_test(pool)
    b = split_pilot_test(pool)
    assert (a["split"] == b["split"]).all()
    assert (a["split"] == "test").sum() == 150 and (a["split"] == "pilot").sum() == 10
    test = a[a["split"] == "test"]
    # Orantılı dağılım: her yoğunluk katmanı ~50
    assert test["density_stratum"].value_counts().between(45, 55).all()


def test_stratified_sample_too_large():
    with pytest.raises(ValueError):
        stratified_sample(_pool(20), 21, ["density_stratum"])


def test_blind_repeat_subset():
    ids = [f"img{i}" for i in range(150)]
    sel = select_blind_repeat(ids, 30, seed=5)
    assert len(set(sel)) == 30 and set(sel) <= set(ids)
    assert sel == select_blind_repeat(ids, 30, seed=5)


def test_illumination_features():
    img = np.zeros((10, 10), dtype=np.uint8)
    img[:5] = 200
    f = illumination_features(img)
    assert f["shadow_fraction"] == 0.5 and f["mean"] == 100


def test_fit_circle_and_polygon_conversion():
    import math

    from src.dataset.annotation_utils import fit_circle

    pts = [(50 + 10 * math.cos(t), 40 + 10 * math.sin(t)) for t in np.linspace(0, 2 * np.pi, 7, endpoint=False)]
    np.testing.assert_allclose(fit_circle(pts), (50, 40, 10), atol=1e-9)
    # Görüntü kenarındaki (x=0) çerçeve noktaları atılır
    arc = [(5 + 10 * math.cos(t), 40 + 10 * math.sin(t)) for t in np.linspace(-1.2, 1.2, 6)]
    np.testing.assert_allclose(fit_circle(arc + [(0, 30), (0, 50)], 100, 100), (5, 40, 10), atol=1e-9)
    assert fit_circle([(1, 1), (2, 2)]) is None
    assert fit_circle([(1, 1), (2, 2), (3, 3)]) is None  # doğrusal
    data = {"imagePath": r"..\..\pilot\img_a.png", "imageWidth": 100, "imageHeight": 100, "shapes": [
        {"label": "crater", "shape_type": "polygon", "points": pts},
        {"label": "crater", "shape_type": "polygon", "points": [(-20 + 10 * math.cos(t), 40 + 10 * math.sin(t)) for t in np.linspace(-1, 1, 5)]},
    ]}
    rec = from_labelme(data)
    assert rec["image_id"] == "img_a" and rec["crater_count"] == 1  # merkezi dışarıdaki alınmaz
    assert from_labelme(data, allow_polygons=False)["crater_count"] == 0


def test_annotation_qc_flags():
    from src.dataset.annotation_qc import qc_labelme

    data = {"imageWidth": 100, "imageHeight": 100, "shapes": [
        {"label": "crater", "shape_type": "circle", "points": [[50, 50], [53, 50]]},       # çap 6 < 8
        {"label": "krater", "shape_type": "circle", "points": [[20, 20], [26, 20]]},       # yanlış etiket
        {"label": "crater", "shape_type": "circle", "points": [[-3, 50], [7, 50]]},        # merkez dışarıda
        {"label": "crater", "shape_type": "circle", "points": [[80, 80], [90, 80]]},
        {"label": "crater", "shape_type": "circle", "points": [[80.5, 80], [90.5, 80]]},   # mükerrer
    ]}
    codes = {(i["idx"], i["code"]) for i in qc_labelme(data)}
    assert {(1, "too_small"), (2, "bad_label"), (3, "center_outside"), (4, "duplicate")} <= codes


def test_labelme_to_coco(tmp_path):
    from src.dataset.export_coco import labelme_dir_to_coco

    Image.new("L", (100, 100)).save(tmp_path / "a.png")
    data = {"imageWidth": 100, "imageHeight": 100, "shapes": [
        {"label": "crater", "shape_type": "circle", "points": [[50, 50], [60, 50]]},
        {"label": "crater", "shape_type": "circle", "points": [[5, 50], [15, 50]]},           # kenarda, kırpılır
        {"label": "crater", "shape_type": "circle", "points": [[50, 50], [52, 50]]},           # çok küçük
        {"label": "crater_uncertain", "shape_type": "circle", "points": [[20, 20], [30, 20]]},
    ]}
    (tmp_path / "a.json").write_text(json.dumps(data), encoding="utf-8")
    coco = labelme_dir_to_coco(tmp_path, tmp_path)
    assert [a["bbox"] for a in coco["annotations"]] == [[40, 40, 20, 20], [0, 40, 15, 20]]
    assert len(labelme_dir_to_coco(tmp_path, tmp_path, ("crater", "crater_uncertain"))["annotations"]) == 3


def test_yolo_import_and_compare(tmp_path):
    from src.dataset.import_yolo import box_to_circle, compare, yolo_dir_to_records

    assert box_to_circle(40, 40, 60, 60, 100, 100) == (50, 50, 10)
    assert box_to_circle(0, 40, 15, 60, 100, 100) == (5, 50, 10)      # sol kenarda kırpılmış
    assert box_to_circle(0, 40, 8, 60, 100, 100) is None              # merkez dışarıda
    Image.new("L", (100, 100)).save(tmp_path / "a.png")
    raw, rev = tmp_path / "raw", tmp_path / "rev"
    raw.mkdir(); rev.mkdir()
    (raw / "classes.txt").write_text("crater\nboulder\n")
    (raw / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n1 0.2 0.2 0.1 0.1\n0 0.8 0.8 0.1 0.1\n")
    (rev / "a_png.rf.abc.txt").write_text("0 0.5 0.5 0.2 0.2\n0 0.3 0.7 0.12 0.12\n")
    r1, r2 = yolo_dir_to_records(raw, tmp_path), yolo_dir_to_records(rev, tmp_path)
    assert r1[0]["crater_count"] == 2 and r2[0]["image_id"] == "a"
    row = compare(r1, r2).iloc[0]
    assert (row.kept, row.deleted, row.added) == (1, 1, 1)


def test_agreement_report():
    from src.dataset.agreement_report import agreement_table, pooled

    first = {"a": build_geometry_record("a", 100, 100, [(20, 20, 5), (60, 60, 20), (80, 20, 6)])}
    rep = {"a": build_geometry_record("a", 100, 100, [(20.5, 20, 5), (60, 61, 20)])}
    df = agreement_table(first, rep)
    r = df.iloc[0]
    assert (r.matched, r.unmatched_first, r.unmatched_repeat, r.unmatched_first_small) == (2, 1, 0, 1)
    assert pooled(df) == pytest.approx(0.8)
