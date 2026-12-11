"""Öğrenci 3 entegrasyon testleri: checkpoint/resume, experiment_runner, run_evaluation ve app.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from app import analyze_lunar_image
from experiments.checkpoint import JSONLCheckpointStore
from experiments.conditions import build_condition_input
from experiments.experiment_runner import run_experiments
from src.dataset.annotation_utils import load_records
from src.evaluation.run_evaluation import evaluate_records, read_jsonl
from src.vlm.model_loader import MockVLMBackend, ModelConfig


def test_conditions_b0_and_k2():
    raw = np.full((32, 32, 3), 90, dtype=np.uint8)
    b0 = build_condition_input("B0", raw, None)
    assert b0.image is not None and b0.geometry_text is None

    geom = {
        "image_id": "img1",
        "width": 32,
        "height": 32,
        "geometry_source": "hough",
        "crater_count": 0,
        "craters": [],
    }
    k2 = build_condition_input("K2", None, geom)
    assert k2.image is None and k2.geometry_text is not None
    assert "Aday sayısı: 0" in k2.geometry_text


def test_checkpoint_append_resume_and_audit(tmp_path: Path):
    store_path = tmp_path / "run.jsonl"
    store = JSONLCheckpointStore(store_path)
    store.append(
        {
            "run_id": "B0-v1",
            "image_id": "img1",
            "question_type": "count",
            "attempt": 1,
            "parse_status": "json_error",
            "parsed_response": None,
        }
    )
    store.append(
        {
            "run_id": "B0-v1",
            "image_id": "img1",
            "question_type": "count",
            "attempt": 2,
            "parse_status": "ok",
            "parsed_response": {"sayi": 4},
        }
    )

    reloaded = JSONLCheckpointStore(store_path)
    assert reloaded.total_rows == 2
    assert reloaded.completed_keys() == {("B0-v1", "img1", "count")}
    audit = reloaded.audit([("B0-v1", "img1", "count"), ("B0-v1", "img2", "count")])
    assert audit["present_unique"] == 1
    assert audit["missing_count"] == 1
    assert audit["retried_count"] == 1
    assert audit["ok_count"] == 1
    assert audit["duplicate_attempt_count"] == 0


def _isolated_config(tmp_path: Path) -> Path:
    """Gerçek ``results/logs`` kayıtlarının üzerine yazılmasın diye logs_dir'i tmp'ye yönlendirir."""
    cfg = yaml.safe_load(Path("configs/experiments.yaml").read_text(encoding="utf-8"))
    for name, split_cfg in cfg["splits"].items():
        split_cfg["logs_dir"] = str(tmp_path / "logs" / name)
    path = tmp_path / "experiments.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


def test_pilot_runner_end_to_end_and_evaluation_compatibility(tmp_path: Path):
    out_dir = tmp_path / "predictions"
    cfg_path = _isolated_config(tmp_path)
    selected = ["B0-v3", "B1-hough-v3", "B2-hough-v3", "B3-hough-v3", "B3-T-hough-v3", "K2-hough-v3"]

    summary1 = run_experiments(
        experiments_config_path=cfg_path,
        split="pilot",
        selected_runs=selected,
        limit=2,
        backend_override="mock",
        out_dir_override=out_dir,
        resume=True,
    )
    # 6 runs × 2 images × 4 questions = 48 queries
    assert summary1["new_queries_executed"] == 48
    assert (out_dir / "k1.json").exists()
    for run_id in selected:
        assert summary1["runs"][run_id]["missing_count"] == 0
        assert summary1["runs"][run_id]["ok_count"] == 8

    # Resume tekrar çalıştırıldığında 0 yeni sorgu yapılmalı
    summary2 = run_experiments(
        experiments_config_path=cfg_path,
        split="pilot",
        selected_runs=selected,
        limit=2,
        backend_override="mock",
        out_dir_override=out_dir,
        resume=True,
    )
    assert summary2["new_queries_executed"] == 0
    assert (tmp_path / "logs" / "pilot" / "run_summary_pilot.json").exists()

    # Öğrenci 1'in run_evaluation.py hattıyla doğrudan uyumluluk testi
    jsonl_files = sorted(out_dir.glob("*.jsonl"))
    df = read_jsonl(jsonl_files)
    ref = load_records("results/geometry/pilot/oracle.json")
    hough = load_records("results/geometry/pilot/hough.json")
    metrics, subgroups = evaluate_records(df, ref, {"hough": hough})
    assert not metrics.empty
    assert set(metrics["arm"]) == {"B0", "B1-hough", "B2-hough", "B3-hough", "B3-T-hough", "K2-hough"}
    assert not subgroups.empty


def test_app_analyze_lunar_image_smoke():
    sample_path = sorted(Path("data/pilot").glob("*.png"))[0]
    img = Image.open(sample_path).convert("RGB")
    backend = MockVLMBackend()
    cfg = ModelConfig(backend="mock")

    out = analyze_lunar_image(img, "count", backend, model_config=cfg)
    assert out["marked_image"].size == img.size
    assert out["mosaic_image"].size == (896, 672)
    assert set(out["results"].keys()) == {"B0", "B1", "B2", "B3"}
    assert all(r["parse_status"] == "ok" for r in out["results"].values())


def test_app_edge_cases_empty_candidates_and_invalid_inputs():
    import pytest

    backend = MockVLMBackend()
    cfg = ModelConfig(backend="mock")

    # Boş aday durumu (düz gri görüntü -> 0 Hough adayı)
    blank = np.full((128, 128, 3), 128, dtype=np.uint8)
    out = analyze_lunar_image(blank, "location", backend, model_config=cfg)
    assert "0 aday" in out["notice"]
    assert out["k1_output"]["count"] == {"sayi": 0}
    assert all(r["parse_status"] == "ok" for r in out["results"].values())

    # Geçersiz girdiler
    with pytest.raises(ValueError):
        analyze_lunar_image(None, "count", backend, model_config=cfg)
    with pytest.raises(ValueError):
        analyze_lunar_image(np.array([]), "count", backend, model_config=cfg)
    with pytest.raises(ValueError):
        analyze_lunar_image("not_an_image", "count", backend, model_config=cfg)  # type: ignore[arg-type]
