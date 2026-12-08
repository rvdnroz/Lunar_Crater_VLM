"""Ay kraterlerinin geometrik kanıt destekli VLM analizi — Gradio prototipi (M26–M29).

Kullanım::

    # Hızlı yerel önizleme (Mock VLM, GPU/ağırlık gerektirmez)
    python app.py --backend mock

    # Gerçek LLaVA-LE modeliyle (macOS MPS/CPU veya CUDA)
    python app.py --backend hf_llava
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from experiments.conditions import build_condition_input, build_k1_outputs
from src.vision.crater_detector import HoughConfig, detect_preprocessed
from src.vision.geometry_generator import geometry_text
from src.vision.multiscale_crop import MosaicConfig
from src.vision.preprocessing import PreprocessingConfig, preprocess_image
from src.vlm.inference import run_single_inference
from src.vlm.model_loader import (
    ModelConfig,
    VLMBackend,
    detect_hardware,
    load_model_config,
    load_vlm,
)
from src.vlm.prompts import QUESTION_TYPES, normalize_question_type

DEFAULT_DETECTOR_CONFIG = Path("configs/detector.yaml")
DEFAULT_MODEL_CONFIG = Path("configs/model.yaml")
COMPARE_CONDITIONS = ("B0", "B1", "B2", "B3")


def _load_detector_configs(
    config_path: Path = DEFAULT_DETECTOR_CONFIG,
) -> tuple[PreprocessingConfig, HoughConfig, MosaicConfig]:
    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    prep = PreprocessingConfig(**settings["preprocessing"])
    hough_raw = dict(settings["hough"])
    profiles = hough_raw.pop("profiles")
    selected = hough_raw.pop("selected_profile")
    hough = HoughConfig(**hough_raw, circle_quality=profiles[selected])
    mosaic = MosaicConfig(**settings["multiscale"])
    return prep, hough, mosaic


def _format_attempt_summary(condition: str, outcome_final: Any) -> str:
    status = outcome_final.parse_status
    latency = outcome_final.latency_ms
    if outcome_final.error and not outcome_final.ok:
        return (
            f"### {condition}\n"
            f"- **Durum:** `{status}` ({latency:.1f} ms)\n"
            f"- **Hata:** {outcome_final.error}\n"
            f"- **Ham yanıt:** `{outcome_final.raw_response}`"
        )
    parsed = outcome_final.parsed_response
    if isinstance(parsed, (dict, list)):
        body = "```json\n" + json.dumps(parsed, indent=2, ensure_ascii=False) + "\n```"
    else:
        body = str(parsed)
    return (
        f"### {condition}\n"
        f"- **Durum:** `{status}` (yöntem: `{outcome_final.parse_method}`, deneme: {outcome_final.attempt}, {latency:.1f} ms)\n\n"
        f"{body}"
    )


def analyze_lunar_image(
    image: Image.Image | np.ndarray | None,
    question_type: str,
    backend: VLMBackend,
    *,
    model_config: ModelConfig | None = None,
    detector_config_path: Path = DEFAULT_DETECTOR_CONFIG,
    conditions: tuple[str, ...] = COMPARE_CONDITIONS,
) -> dict[str, Any]:
    """Kullanıcı görüntüsünde Hough aday tespiti ve B0–B3 karşılaştırmasını çalıştırır."""
    if image is None:
        raise ValueError("Lütfen geçerli bir Ay yüzeyi görüntüsü yükleyin.")

    if isinstance(image, Image.Image):
        pil_rgb = image.convert("RGB")
        rgb = np.asarray(pil_rgb)
    elif isinstance(image, np.ndarray):
        if image.size == 0 or image.ndim not in (2, 3):
            raise ValueError("Geçersiz görüntü dizisi.")
        pil_rgb = Image.fromarray(image.astype(np.uint8)).convert("RGB")
        rgb = np.asarray(pil_rgb)
    else:
        raise ValueError("Desteklenmeyen görüntü biçimi.")

    canonical_q = normalize_question_type(question_type)
    prep_cfg, hough_cfg, mosaic_cfg = _load_detector_configs(detector_config_path)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / "upload.png"
        pil_rgb.save(tmp_path)
        stages = preprocess_image(tmp_path, prep_cfg)
    hough_record = detect_preprocessed("user_upload", stages, prep_cfg, hough_cfg)
    k1_output = build_k1_outputs(hough_record)
    geom_txt = geometry_text(hough_record)

    b1_input = build_condition_input("B1", rgb, hough_record)
    b3_input = build_condition_input("B3", rgb, hough_record, mosaic_cfg)

    results: dict[str, dict[str, Any]] = {}
    markdown_blocks: list[str] = []

    for cond in conditions:
        if cond == "B0":
            cond_input = build_condition_input("B0", rgb, None)
        elif cond == "B1":
            cond_input = b1_input
        elif cond == "B2":
            cond_input = build_condition_input("B2", rgb, hough_record)
        elif cond == "B3":
            cond_input = b3_input
        else:
            cond_input = build_condition_input(cond, rgb, hough_record, mosaic_cfg)

        outcome = run_single_inference(
            backend,
            image=cond_input.image,
            condition=cond,
            question_type=canonical_q,
            geometry_text=cond_input.geometry_text,
            config=model_config,
        )
        final = outcome.final
        results[cond] = {
            "parse_status": final.parse_status,
            "parse_method": final.parse_method,
            "attempt": final.attempt,
            "latency_ms": final.latency_ms,
            "parsed_response": final.parsed_response,
            "raw_response": final.raw_response,
            "error": final.error,
        }
        markdown_blocks.append(_format_attempt_summary(cond, final))

    notice = (
        "Not: Hough dedektörü bu görüntüde aday krater bulamadı (0 aday). "
        "Boş aday listesi geçerli bir geometrik kanıt olarak işlendi."
        if hough_record["crater_count"] == 0
        else f"Hough dedektörü {hough_record['crater_count']} krater adayı tespit etti."
    )

    return {
        "notice": notice,
        "marked_image": b1_input.image,
        "mosaic_image": b3_input.image,
        "geometry_text": geom_txt,
        "k1_output": k1_output,
        "results": results,
        "comparison_markdown": "\n\n---\n\n".join(markdown_blocks),
    }


def build_demo(
    *,
    model_config_path: Path = DEFAULT_MODEL_CONFIG,
    detector_config_path: Path = DEFAULT_DETECTOR_CONFIG,
    backend_override: str | None = None,
    model_id_override: str | None = None,
    device_override: str | None = None,
) -> Any:
    """Gradio Blocks arayüzünü oluşturur."""
    import gradio as gr

    base_cfg = load_model_config(model_config_path)
    effective_cfg = ModelConfig(
        model_id=model_id_override or base_cfg.model_id,
        model_version=base_cfg.model_version,
        revision=base_cfg.revision,
        backend=backend_override or base_cfg.backend,
        device=device_override or base_cfg.device,
        dtype=base_cfg.dtype,
        quantization=base_cfg.quantization,
        generation=base_cfg.generation,
        retry_on_parse_failure=base_cfg.retry_on_parse_failure,
        k2_image_mode=base_cfg.k2_image_mode,
        k2_neutral_size=base_cfg.k2_neutral_size,
        k2_neutral_fill=base_cfg.k2_neutral_fill,
    )

    state: dict[str, VLMBackend | None] = {"backend": None}

    def _get_backend() -> VLMBackend:
        if state["backend"] is None:
            state["backend"] = load_vlm(effective_cfg)
        return state["backend"]

    def _run_ui(image: Image.Image | None, question_type: str):
        if image is None:
            return None, None, "", "", "⚠️ Lütfen bir Ay yüzeyi görüntüsü yükleyin."
        try:
            backend = _get_backend()
            out = analyze_lunar_image(
                image=image,
                question_type=question_type,
                backend=backend,
                model_config=effective_cfg,
                detector_config_path=detector_config_path,
            )
            k1_json = json.dumps(out["k1_output"], indent=2, ensure_ascii=False)
            return (
                out["marked_image"],
                out["mosaic_image"],
                out["geometry_text"],
                k1_json,
                f"**{out['notice']}**\n\n{out['comparison_markdown']}",
            )
        except MemoryError:
            return (
                None,
                None,
                "",
                "",
                "❌ Bellek yetersiz (OOM). Daha küçük bir görüntü deneyin veya CUDA/4-bit ortam kullanın.",
            )
        except Exception as exc:
            return (
                None,
                None,
                "",
                "",
                f"❌ Analiz sırasında hata oluştu ({type(exc).__name__}): {exc}",
            )

    hw = detect_hardware()
    pilot_examples = sorted(Path("data/pilot").glob("*.png"))[:4]

    with gr.Blocks(title="Lunar Crater VLM — B0–B3 Karşılaştırma") as demo:
        gr.Markdown(
            "# Ay Yüzeyi Krater Analizi (Lunar Crater VLM)\n"
            f"Arka uç: `{effective_cfg.backend}` · Model: `{effective_cfg.model_version}` · "
            f"Sistem: `{hw['system']} / {hw['machine']}`"
        )
        with gr.Row():
            with gr.Column(scale=1):
                img_in = gr.Image(type="pil", label="Ay Yüzeyi Görüntüsü")
                q_in = gr.Radio(
                    choices=list(QUESTION_TYPES),
                    value="count",
                    label="Soru Türü",
                )
                run_btn = gr.Button("B0–B3 Analizini Çalıştır", variant="primary")
                if pilot_examples:
                    gr.Examples(
                        examples=[[str(p), "count"] for p in pilot_examples],
                        inputs=[img_in, q_in],
                        label="Örnek Pilot Görüntüleri",
                    )
            with gr.Column(scale=2):
                with gr.Row():
                    marked_out = gr.Image(type="pil", label="Hough İşaretli Görüntü (B1)")
                    mosaic_out = gr.Image(type="pil", label="Çok Ölçekli Mozaik (B3)")
                comparison_out = gr.Markdown(label="B0–B3 VLM Karşılaştırması")
                with gr.Accordion("Hough Geometri Metni ve K1 Dedektör Çıktısı", open=False):
                    geom_out = gr.Textbox(label="Geometrik Aday Metni", lines=8)
                    k1_out = gr.Code(label="K1 Doğrudan Dedektör Çıktısı", language="json")

        run_btn.click(
            fn=_run_ui,
            inputs=[img_in, q_in],
            outputs=[marked_out, mosaic_out, geom_out, k1_out, comparison_out],
        )

    return demo


def main() -> None:  # pragma: no cover
    ap = argparse.ArgumentParser(description="Lunar Crater VLM Gradio prototipi")
    ap.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CONFIG)
    ap.add_argument("--detector-config", type=Path, default=DEFAULT_DETECTOR_CONFIG)
    ap.add_argument("--backend", choices=("hf_llava", "mock"), default="mock")
    ap.add_argument("--model-id", type=str, default=None)
    ap.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default=None)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()

    demo = build_demo(
        model_config_path=args.model_config,
        detector_config_path=args.detector_config,
        backend_override=args.backend,
        model_id_override=args.model_id,
        device_override=args.device,
    )
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":  # pragma: no cover
    main()
