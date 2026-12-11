from unittest.mock import patch

import numpy as np
import pytest

from experiments.conditions import build_condition_input, build_k1_outputs
from src.dataset.annotation_utils import build_geometry_record, craters_to_pixels
from src.evaluation.run_evaluation import evaluate_k1
from src.vision.multiscale_crop import MosaicConfig
from src.vision.candidate_contrast import interior_contrast_ratio
from src.vision.crater_detector import HoughConfig, detect_craters
from src.vision.ring_proposals import RingProposalConfig, ring_proposals, visible_arc_proposals


def test_scaled_hough_bands_emit_native_coordinates():
    config = HoughConfig(1, 4, 4, 16, 1.5, 0, 0.75, 120, 0.7, ((4, 8), (8, 16)))
    gray = np.zeros((60, 120), dtype=np.uint8)
    edges = np.zeros((20, 40), dtype=np.uint8)
    detection = np.array([[[31, 16, 24]]], dtype=np.float32)
    with patch("src.vision.crater_detector.cv2.HoughCircles", return_value=detection) as hough:
        record = detect_craters("scaled", gray, edges, config, scale=3)

    assert [(call.kwargs["minRadius"], call.kwargs["maxRadius"]) for call in hough.call_args_list] == [
        (12, 24), (24, 48),
    ]
    assert (record["width"], record["height"]) == (40, 20)
    np.testing.assert_allclose(craters_to_pixels(record), [[10, 5, 8]])


def test_radial_support_uses_native_radius_for_threshold():
    config = HoughConfig(
        1, 4, 4, 16, 1.5, 0.8, 0.5, 100, 0.7,
        min_radial_support=0.85, large_radius_radial_support=(10, 0.73),
    )
    gray = np.zeros((40, 40), dtype=np.uint8)
    found = np.array([[[20.5, 20.5, 16], [50.5, 50.5, 20]]], dtype=np.float32)
    with (
        patch("src.vision.crater_detector.cv2.HoughCircles", return_value=found),
        patch("src.vision.crater_detector.edge_confidence", return_value=np.array([0.9, 0.9])),
        patch("src.vision.crater_detector.radial_gradient_support", return_value=np.array([0.8, 0.8])),
    ):
        record = detect_craters(
            "scaled", np.zeros((80, 80), dtype=np.uint8), gray, config, scale=2, native_gray=gray
        )

    np.testing.assert_allclose(craters_to_pixels(record), [[25, 25, 10]])


def test_ring_proposals_find_an_annulus_at_native_resolution():
    y, x = np.ogrid[:64, :64]
    distance = np.hypot(x - 35, y - 27)
    gray = np.where(distance <= 9, 200, 50).astype(np.uint8)
    proposals = ring_proposals(gray, 8, 10, 0.35)
    assert np.linalg.norm(proposals[0, :2] - [35, 27]) <= 1
    assert abs(proposals[0, 2] - 9) <= 1


def test_visible_arc_proposals_include_circle_cut_by_image_border():
    y, x = np.ogrid[:80, :80]
    distance = np.hypot(x - 4, y - 40)
    gray = np.where(distance <= 23, 200, 50).astype(np.uint8)
    proposals = visible_arc_proposals(gray, 19, 31, 0.20)
    near = (np.linalg.norm(proposals[:10, :2] - [4, 40], axis=1) <= 3)
    assert np.any(near & (np.abs(proposals[:10, 2] - 23) <= 2))


def test_ring_adds_new_candidates_without_replacing_hough_detections():
    config = HoughConfig(
        1, 4, 4, 16, 1.5, 0, 0.5, 100, 0.7,
        ring=RingProposalConfig(0.8, 0.8, 0.8, 1),
    )
    gray = np.zeros((60, 60), dtype=np.uint8)
    found = np.array([[[12, 12, 8]]], dtype=np.float32)
    proposals = np.array([[12, 12, 8], [32, 30, 7], [48, 48, 8]], dtype=float)
    with (
        patch("src.vision.crater_detector.cv2.HoughCircles", return_value=found),
        patch("src.vision.crater_detector.ring_proposals", return_value=proposals),
        patch("src.vision.crater_detector.edge_confidence", side_effect=[np.ones(1), np.ones(3)]),
        patch("src.vision.crater_detector.radial_gradient_support", return_value=np.ones(3)),
    ):
        record = detect_craters("ring", gray, gray, config, native_gray=gray)

    np.testing.assert_allclose(craters_to_pixels(record), [[12, 12, 8], [32, 30, 7]])


def test_interior_contrast_distinguishes_local_shading_from_terrain_gradient():
    y, x = np.ogrid[:64, :64]
    radius = 10
    circle = np.array([[32, 32, radius]])
    gradient = np.broadcast_to(128 + 3 * (x - 32), (64, 64)).astype(np.uint8)
    local = np.where(np.hypot(x - 32, y - 32) <= radius, gradient, 128).astype(np.uint8)
    assert interior_contrast_ratio(local, circle)[0] >= 1.5
    assert interior_contrast_ratio(gradient, circle)[0] < 1.5


def test_recovery_filters_candidates_before_counting_them_against_budget():
    config = HoughConfig(
        1, 4, 4, 16, 1.5, 0, 0.5, 100, 0.7,
        recovery_ring=RingProposalConfig(0.4, 0.65, 0.6, 1, 30, 2.5),
    )
    gray = np.zeros((60, 60), dtype=np.uint8)
    found = np.array([[[12, 12, 8]]], dtype=np.float32)
    proposals = np.array([[32, 30, 7], [48, 48, 8]], dtype=float)
    with (
        patch("src.vision.crater_detector.cv2.HoughCircles", return_value=found),
        patch("src.vision.crater_detector.ring_proposals", return_value=proposals),
        patch("src.vision.crater_detector.edge_confidence", side_effect=[np.ones(1), np.ones(2)]),
        patch("src.vision.crater_detector.radial_gradient_support", return_value=np.ones(2)),
        patch("src.vision.crater_detector.directional_contrast",
              return_value=(np.array([20, 40]), np.array([1, 10]))),
    ):
        record = detect_craters("recovery", gray, gray, config, native_gray=gray)

    np.testing.assert_allclose(craters_to_pixels(record), [[12, 12, 8], [48, 48, 8]])


def test_large_clipped_candidate_can_be_joined_by_independent_complete_circle():
    config = HoughConfig(
        1, 4, 4, 55, 1.5, 0, 0.5, 100, 0.7,
        large_ring=RingProposalConfig(0.1, 0.75, 0.60, 1, min_extra_complete_contrast=60),
    )
    gray = np.zeros((128, 128), dtype=np.uint8)
    proposals = np.array([[25, 2, 22], [85, 30, 19], [40, 85, 20]], dtype=float)
    with (
        patch("src.vision.crater_detector.cv2.HoughCircles", return_value=None),
        patch("src.vision.crater_detector.visible_arc_proposals", return_value=proposals),
        patch("src.vision.crater_detector.edge_confidence", side_effect=[np.empty(0), np.ones(3)]),
        patch("src.vision.crater_detector.radial_gradient_support", return_value=np.ones(3)),
        patch("src.vision.crater_detector.directional_contrast",
              return_value=(np.array([85, 45, 75]), np.zeros(3))),
    ):
        record = detect_craters("arc", gray, gray, config, native_gray=gray)

    np.testing.assert_allclose(craters_to_pixels(record), [[25, 2, 22], [40, 85, 20]])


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
