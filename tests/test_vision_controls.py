import numpy as np
import pytest

from experiments.conditions import build_condition_input, build_k1_outputs
from src.dataset.annotation_utils import build_geometry_record
from src.evaluation.run_evaluation import evaluate_k1
from src.vision.multiscale_crop import MosaicConfig


@pytest.mark.parametrize("source", ["oracle", "hough", "corrupted"])
def test_boundary_mosaic_and_condition_inputs(source):
    raw = np.full((30, 60, 3), 111, dtype=np.uint8)
    record = build_geometry_record("edge", 60, 30, [(59, 0, 5), (20, 10, 2)], source)
    config = MosaicConfig(32, 1, (1.5, 3.0))
    b1 = build_condition_input("B1", raw, record)
    assert b1.geometry_text is None
    assert not np.array_equal(np.asarray(b1.image), raw)
    b2 = build_condition_input("B2", raw, record)
    np.testing.assert_array_equal(np.asarray(b2.image), raw)
    assert b2.geometry_text is not None
    b3 = build_condition_input("B3", raw, record, config)
    assert b3.image.size == (128, 32)
    assert b3.geometry_text == b2.geometry_text
    metadata = b3.mosaic_transforms
    assert metadata["displayed_candidate_count"] == 1
    assert len(metadata["crops"]) == 2
    for crop in metadata["crops"]:
        assert crop["candidate_id"] == 1
        assert crop["visible_source_box_xyxy"][1:3] == [0, 60]
        forward = np.asarray(crop["source_to_mosaic"]).reshape(2, 3)
        backward = np.asarray(crop["mosaic_to_source"]).reshape(2, 3)
        center = np.array([59.5, 0.5, 1.0])
        mapped = forward @ center
        x0, y0, x1, y1 = crop["mosaic_box_xyxy"]
        np.testing.assert_allclose(mapped, [(x0 + x1) / 2, (y0 + y1) / 2])
        np.testing.assert_allclose(backward @ [*mapped, 1.0], center[:2])
    if source == "hough":
        b3t = build_condition_input("B3-T", raw, record)
        np.testing.assert_array_equal(np.asarray(b3t.image), np.asarray(b1.image))
        assert b3t.geometry_text == b2.geometry_text
    else:
        with pytest.raises(ValueError, match="Hough"):
            build_condition_input("B3-T", raw, record)


def test_empty_mosaic_and_k1():
    raw = np.full((20, 40), 111, dtype=np.uint8)
    record = build_geometry_record("empty", 40, 20, [], "hough")
    b3 = build_condition_input("B3", raw, record, MosaicConfig(32, 1, (1.5, 3.0)))
    assert b3.mosaic_transforms["crops"] == []
    assert not np.asarray(b3.image)[:, 64:].any()
    k1 = build_k1_outputs(record)
    assert k1["count"] == {"sayi": 0}
    assert k1["location"] == k1["size"] == {"craters": []}


def test_k1_sizes_use_largest_three_candidates():
    circles = [(10, 10, 2), (30, 10, 5), (50, 10, 4), (70, 10, 3)]
    hough = build_geometry_record("img", 90, 30, circles, "hough")
    oracle = build_geometry_record("img", 90, 30, circles, "oracle")
    k1 = build_k1_outputs(hough)
    assert k1["count"]["sayi"] == len(k1["location"]["craters"]) == 4
    assert [c["r"] for c in k1["size"]["craters"]] == [5 / 90, 4 / 90, 3 / 90]
    metrics, _ = evaluate_k1({"img": oracle}, {"img": hough})
    rows = metrics.set_index("question_type")
    assert rows.loc["location", "n_pred"] == 4
    assert rows.loc["size", "n_pred"] == rows.loc["size", "tp"] == 3
