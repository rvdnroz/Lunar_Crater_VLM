"""Öğrenci 3 birim testleri: promptlar, ayrıştırıcı, yükleyici ve çıkarım/tekrar (M07–M13, M19)."""

from __future__ import annotations

import pytest
from PIL import Image

from src.vlm.inference import make_neutral_image, run_single_inference
from src.vlm.model_loader import (
    MockVLMBackend,
    ModelConfig,
    load_model_config,
    resolve_quantization_mode,
)
from src.vlm.prompts import CONDITIONS, QUESTION_TYPES, build_prompt
from src.vlm.response_parser import parse_response


def test_prompts_enforce_k3_geometry_rules():
    sample_geom = "Aday sayısı: 1\nid=1 x=0.25 y=0.42 r=0.08\n"
    for q in QUESTION_TYPES:
        p_b0 = build_prompt("B0", q)
        p_b1 = build_prompt("B1", q)
        assert "Geometric Candidate Evidence" not in p_b0
        assert "Geometric Candidate Evidence" not in p_b1
        with pytest.raises(ValueError, match="K3"):
            build_prompt("B0", q, geometry_text=sample_geom)
        with pytest.raises(ValueError, match="K3"):
            build_prompt("B1", q, geometry_text=sample_geom)

        for cond in ("B2", "B3", "B3-T", "K2"):
            with pytest.raises(ValueError, match="metinsel geometri"):
                build_prompt(cond, q)
            p = build_prompt(cond, q, geometry_text=sample_geom)
            assert "Candidate count: 1" in p
            assert "id=1 x=0.25 y=0.42 r=0.08" in p

    # K1: konum sorusu tüm koşullarda x, y ve r istemelidir; v3 şema örnek sayı kopyalamasını önler.
    for cond in CONDITIONS:
        geom = None if cond in ("B0", "B1") else sample_geom
        loc_prompt = build_prompt(cond, "location", geometry_text=geom)
        assert '"r"' in loc_prompt and '"x"' in loc_prompt and '"y"' in loc_prompt
        assert "<float>" in loc_prompt and "0.42, \"r\": 0.08" not in loc_prompt
        cnt_prompt = build_prompt(cond, "count", geometry_text=geom)
        assert "<integer>" in cnt_prompt and '{"count": 5}' not in cnt_prompt


def test_response_parser_json_and_regex_fallbacks():
    # Sayım: JSON, fenced JSON ve regex
    assert parse_response('{"sayi": 7}', "count").parsed_response == {"sayi": 7}
    assert parse_response('```json\n{"count": 3}\n```', "count").parsed_response == {"sayi": 3}
    res_rx = parse_response("Bu görüntüde toplam 12 krater var.", "count")
    assert res_rx.ok and res_rx.method == "regex" and res_rx.parsed_response == {"sayi": 12}
    assert not parse_response("sayı belirlenemedi", "count").ok

    # Konum: r mevcut (birincil IoU) ve r eksik (K1 ikincil merkez eşleşmesi)
    loc_full = parse_response('{"craters": [{"x": 0.25, "y": 0.42, "r": 0.08}]}', "location")
    assert loc_full.ok and loc_full.method == "json"
    loc_xy = parse_response('{"craters": [{"x": 0.25, "y": 0.42}]}', "location")
    assert loc_xy.ok and loc_xy.parsed_response == {"craters": [{"x": 0.25, "y": 0.42}]}

    # Boyut: r zorunlu (K2)
    assert not parse_response('{"craters": [{"x": 0.25, "y": 0.42}]}', "size").ok
    size_rx = parse_response("En büyük krater: x=0.5, y=0.5, r=0.12", "size")
    assert size_rx.ok and size_rx.method == "regex"
    assert size_rx.parsed_response == {"craters": [{"x": 0.5, "y": 0.5, "r": 0.12}]}

    # Boş liste geçerli
    empty_res = parse_response('{"craters": []}', "location")
    assert empty_res.ok and empty_res.parsed_response == {"craters": []}

    # Aralık dışı koordinat reddedilir
    assert not parse_response('{"craters": [{"x": 1.5, "y": 0.2, "r": 0.1}]}', "location").ok

    # Morfoloji serbest metin
    morph = parse_response("Krater kenarları keskin ve örtüşen küçük çukurlar var.", "morphology")
    assert morph.ok and morph.method == "text"
    assert not parse_response("  ", "morphology").ok


def test_inference_retries_once_and_preserves_both_attempts():
    backend = MockVLMBackend(fail_first_n=1)
    img = Image.new("RGB", (64, 64), color=(100, 100, 100))
    cfg = ModelConfig(backend="mock", retry_on_parse_failure=1)

    outcome = run_single_inference(
        backend,
        image=img,
        condition="B0",
        question_type="count",
        config=cfg,
    )
    assert len(outcome.attempts) == 2
    assert outcome.attempts[0].attempt == 1
    assert not outcome.attempts[0].ok
    assert outcome.attempts[1].attempt == 2
    assert outcome.attempts[1].ok
    assert outcome.final.parsed_response == {"sayi": 2}


def test_k2_neutral_image_mode_and_macos_quantization_guard():
    backend = MockVLMBackend()
    cfg = ModelConfig(backend="mock", k2_image_mode="neutral_gray", k2_neutral_size=(32, 32))
    geom = "Aday sayısı: 1\nid=1 x=0.5 y=0.5 r=0.1\n"

    outcome = run_single_inference(
        backend,
        image=None,
        condition="K2",
        question_type="location",
        geometry_text=geom,
        config=cfg,
    )
    assert outcome.ok
    assert outcome.final.k2_image_mode == "neutral_gray"
    assert outcome.final.parsed_response == {"craters": [{"x": 0.5, "y": 0.5, "r": 0.1}]}

    neutral = make_neutral_image((32, 32), 128)
    assert neutral.size == (32, 32) and neutral.mode == "RGB"

    # macOS MPS / CPU üzerinde auto -> none, açık 4bit -> RuntimeError
    assert resolve_quantization_mode("auto", "mps") == "none"
    assert resolve_quantization_mode("auto", "cpu") == "none"
    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_quantization_mode("4bit", "mps")


def test_load_model_config_yaml():
    cfg = load_model_config("configs/model.yaml")
    assert cfg.model_version == "llava-1.5-13b-hf-v1"
    assert cfg.generation.do_sample is False
    assert cfg.generation.temperature == 0.0
    assert cfg.generation.tokens_for("count") == 128
    assert cfg.retry_on_parse_failure == 1
