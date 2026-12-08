"""Deterministik VLM çıkarımı, kaynak ölçümü ve tek yeniden sorgulama mantığı (M04, M09, M12, M19)."""

from __future__ import annotations

import resource
import sys
import time
from dataclasses import dataclass
from typing import Any

from PIL import Image

from src.vlm.model_loader import ModelConfig, VLMBackend
from src.vlm.prompts import PROMPT_VERSION, build_prompt, normalize_question_type
from src.vlm.response_parser import ParseResult, parse_response


@dataclass(frozen=True)
class InferenceAttempt:
    """Tek bir model çağrısının (deneme 1 veya 2) eksiksiz kaydı."""

    attempt: int
    prompt: str
    raw_response: str | None
    parsed_response: dict[str, Any] | str | None
    parse_status: str
    parse_method: str
    latency_ms: float
    peak_vram_mb: float | None
    peak_ram_mb: float | None
    k2_image_mode: str | None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.parse_status == "ok"


@dataclass(frozen=True)
class InferenceOutcome:
    """Bir soru için tüm denemeleri (ham yanıtlar üzerine yazılmadan) tutar."""

    attempts: tuple[InferenceAttempt, ...]

    @property
    def final(self) -> InferenceAttempt:
        return self.attempts[-1]

    @property
    def ok(self) -> bool:
        return self.final.ok


def make_neutral_image(size: tuple[int, int] = (224, 224), fill: int = 128) -> Image.Image:
    """K2 (yalnızca metin) koşulunda görüntü zorunluysa sabit nötr gri RGB görüntü üretir (M19/P05)."""
    width, height = int(size[0]), int(size[1])
    if width <= 0 or height <= 0:
        raise ValueError("Nötr görüntü boyutları pozitif olmalı.")
    val = max(0, min(255, int(fill)))
    return Image.new("RGB", (width, height), color=(val, val, val))


def _reset_vram_peak(device: str) -> None:
    if device != "cuda":
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def measure_memory_mb(device: str) -> tuple[float | None, float | None]:
    """(peak_vram_mb, ram_mb) değerlerini ölçer; macOS/MPS, CUDA ve CPU ile uyumludur."""
    peak_vram_mb: float | None = None
    ram_mb: float | None = None

    try:
        import psutil

        ram_mb = round(psutil.Process().memory_info().rss / (1024**2), 2)
    except Exception:
        try:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # macOS bayt, Linux kilobayt döndürür.
            ram_mb = round(rss / (1024**2 if sys.platform == "darwin" else 1024), 2)
        except Exception:
            ram_mb = None

    if device == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        except Exception:
            pass
    elif device == "mps":
        try:
            import torch

            if hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
                peak_vram_mb = round(torch.mps.current_allocated_memory() / (1024**2), 2)
        except Exception:
            pass

    return peak_vram_mb, ram_mb


def run_single_inference(
    backend: VLMBackend,
    *,
    image: Image.Image | None,
    condition: str,
    question_type: str,
    geometry_text: str | None = None,
    config: ModelConfig | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> InferenceOutcome:
    """Bir (görüntü, koşul, soru) üçlüsü için deterministik çıkarım ve gerekirse 1 tekrar çalıştırır.

    K5 / M12: Ayrıştırma başarısız olursa aynı komutla ``retry_on_parse_failure`` kez yeniden sorulur
    ve her deneme ayrı ``InferenceAttempt`` olarak saklanır (ham yanıtlar üzerine yazılmaz).
    """
    cfg = config or ModelConfig(backend=backend.backend_name, model_version=backend.model_version)
    canonical_q = normalize_question_type(question_type)
    prompt = build_prompt(
        condition=condition,
        question_type=canonical_q,
        geometry_text=geometry_text,
        prompt_version=prompt_version,
    )

    k2_mode_used: str | None = None
    effective_image = image
    if condition == "K2":
        k2_mode_used = cfg.k2_image_mode
        if cfg.k2_image_mode == "neutral_gray":
            effective_image = make_neutral_image(cfg.k2_neutral_size, cfg.k2_neutral_fill)
        elif cfg.k2_image_mode == "none":
            effective_image = None
        else:
            raise ValueError(f"Geçersiz k2_image_mode: {cfg.k2_image_mode!r}")
    elif effective_image is None:
        raise ValueError(f"{condition} koşulu için görüntü gereklidir.")

    max_attempts = 1 + max(0, int(cfg.retry_on_parse_failure))
    max_new_tokens = cfg.generation.tokens_for(canonical_q)
    attempts: list[InferenceAttempt] = []

    for attempt_num in range(1, max_attempts + 1):
        _reset_vram_peak(backend.device)
        t0 = time.perf_counter()
        raw_response: str | None = None
        runtime_error: str | None = None
        try:
            raw_response = backend.generate(
                effective_image,
                prompt,
                max_new_tokens=max_new_tokens,
                do_sample=cfg.generation.do_sample,
                temperature=cfg.generation.temperature,
                top_p=cfg.generation.top_p,
            )
        except Exception as exc:
            runtime_error = f"{type(exc).__name__}: {exc}"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        peak_vram_mb, peak_ram_mb = measure_memory_mb(backend.device)

        if runtime_error is not None:
            attempt_record = InferenceAttempt(
                attempt=attempt_num,
                prompt=prompt,
                raw_response=None,
                parsed_response=None,
                parse_status="runtime_error",
                parse_method="failed",
                latency_ms=latency_ms,
                peak_vram_mb=peak_vram_mb,
                peak_ram_mb=peak_ram_mb,
                k2_image_mode=k2_mode_used,
                error=runtime_error,
            )
        else:
            parsed: ParseResult = parse_response(raw_response, canonical_q)
            attempt_record = InferenceAttempt(
                attempt=attempt_num,
                prompt=prompt,
                raw_response=raw_response,
                parsed_response=parsed.parsed_response,
                parse_status=parsed.parse_status,
                parse_method=parsed.method,
                latency_ms=latency_ms,
                peak_vram_mb=peak_vram_mb,
                peak_ram_mb=peak_ram_mb,
                k2_image_mode=k2_mode_used,
                error=parsed.error,
            )

        attempts.append(attempt_record)
        if attempt_record.ok or runtime_error is not None:
            break

    return InferenceOutcome(attempts=tuple(attempts))
