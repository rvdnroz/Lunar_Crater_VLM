"""v3.1 ayarları: 3 ondalıklı geometri metni; v3 davranışı değişmez."""

from pathlib import Path

import yaml

from src.vision.geometry_generator import geometry_text
from src.vlm.model_loader import load_model_config

RECORD = {
    "image_id": "x", "width": 100, "height": 100, "geometry_source": "oracle", "crater_count": 1,
    "craters": [{"id": 1, "x": 0.123456789, "y": 0.5, "r": 0.0123456}],
}


def test_geometry_text_decimals():
    assert "x=0.12345679 y=0.5 r=0.0123456" in geometry_text(RECORD)
    assert "x=0.123 y=0.500 r=0.012" in geometry_text(RECORD, 3)


def test_v31_differs_only_in_location_tokens():
    old = load_model_config("configs/model.yaml").generation.max_new_tokens_by_question
    new = load_model_config("configs/model_v31.yaml").generation.max_new_tokens_by_question
    assert new == {**old, "location": 2048}


def test_v31_matrix_matches_v3():
    def matrix(name):
        runs = yaml.safe_load(Path(name).read_text(encoding="utf-8"))["runs"]
        return sorted((r["condition"], str(r["geometry_source"])) for r in runs)

    assert matrix("configs/experiments_v31.yaml") == matrix("configs/experiments.yaml")
