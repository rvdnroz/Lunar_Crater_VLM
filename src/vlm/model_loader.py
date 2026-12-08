"""LLaVA-LE / LLaVA-1.5 model yükleyici, cihaz/nicemleme yönetimi ve Mock arka ucu (M01–M06)."""

from __future__ import annotations

import gc
import json
import platform
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml
from PIL import Image

from src.vlm.prompts import QUESTION_TYPES


@dataclass(frozen=True)
class QuantizationConfig:
    mode: str = "auto"  # "auto" | "4bit" | "8bit" | "none"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: str = "float16"
    enable_cpu_offload: bool = False
    max_memory_gpu_gib: float | None = None


@dataclass(frozen=True)
class GenerationConfig:
    do_sample: bool = False
    temperature: float = 0.0
    top_p: float = 1.0
    max_new_tokens: int = 512
    max_new_tokens_by_question: dict[str, int] = field(
        default_factory=lambda: {
            "count": 128,
            "location": 768,
            "size": 256,
            "morphology": 512,
        }
    )

    def tokens_for(self, question_type: str) -> int:
        return int(self.max_new_tokens_by_question.get(question_type, self.max_new_tokens))


@dataclass(frozen=True)
class ModelConfig:
    model_id: str = "llava-hf/llava-1.5-13b-hf"
    model_version: str = "llava-1.5-13b-hf-v1"
    revision: str | None = None
    backend: str = "hf_llava"  # "hf_llava" | "mock"
    device: str = "auto"  # "auto" | "cuda" | "mps" | "cpu"
    dtype: str = "auto"  # "auto" | "float16" | "bfloat16" | "float32"
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    retry_on_parse_failure: int = 1
    k2_image_mode: str = "neutral_gray"  # "none" | "neutral_gray"
    k2_neutral_size: tuple[int, int] = (224, 224)
    k2_neutral_fill: int = 128


def load_model_config(path: str | Path) -> ModelConfig:
    """``configs/model.yaml`` dosyasından ``ModelConfig`` yükler."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    quant = QuantizationConfig(**(raw.get("quantization") or {}))
    gen_raw = dict(raw.get("generation") or {})
    gen = GenerationConfig(**gen_raw)
    neutral_size = tuple(raw.get("k2_neutral_size", (224, 224)))
    if len(neutral_size) != 2:
        raise ValueError("k2_neutral_size iki tam sayıdan oluşmalı: [genişlik, yükseklik].")
    return ModelConfig(
        model_id=str(raw.get("model_id", ModelConfig.model_id)),
        model_version=str(raw.get("model_version", ModelConfig.model_version)),
        revision=raw.get("revision"),
        backend=str(raw.get("backend", ModelConfig.backend)),
        device=str(raw.get("device", ModelConfig.device)),
        dtype=str(raw.get("dtype", ModelConfig.dtype)),
        quantization=quant,
        generation=gen,
        retry_on_parse_failure=int(raw.get("retry_on_parse_failure", 1)),
        k2_image_mode=str(raw.get("k2_image_mode", "neutral_gray")),
        k2_neutral_size=(int(neutral_size[0]), int(neutral_size[1])),
        k2_neutral_fill=int(raw.get("k2_neutral_fill", 128)),
    )


def detect_hardware() -> dict[str, Any]:
    """Çalışma ortamının işletim sistemi, CPU/RAM ve GPU (CUDA/MPS) bilgisini döndürür."""
    info: dict[str, Any] = {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch_available": False,
        "cuda_available": False,
        "mps_available": False,
        "cuda_device_name": None,
        "cuda_vram_gib": None,
        "ram_total_gib": None,
    }
    try:
        import psutil

        info["ram_total_gib"] = round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:
        pass

    try:
        import torch

        info["torch_available"] = True
        info["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            info["cuda_available"] = True
            props = torch.cuda.get_device_properties(0)
            info["cuda_device_name"] = props.name
            info["cuda_vram_gib"] = round(props.total_memory / (1024**3), 2)
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            info["mps_available"] = True
    except Exception:
        pass
    return info


def resolve_device(requested: str = "auto") -> str:
    """İstenen cihazı donanıma göre çözümler: ``cuda`` > ``mps`` > ``cpu``."""
    req = requested.strip().lower()
    if req in ("cuda", "mps", "cpu"):
        return req
    if req != "auto":
        raise ValueError(f"Geçersiz cihaz seçimi: {requested!r}")
    hw = detect_hardware()
    if hw["cuda_available"]:
        return "cuda"
    if hw["mps_available"]:
        return "mps"
    return "cpu"


def resolve_quantization_mode(requested: str, device: str) -> str:
    """Cihaza uygun nicemleme kipini belirler (macOS/MPS/CPU'da bitsandbytes kullanılmaz)."""
    req = requested.strip().lower()
    if req not in ("auto", "4bit", "8bit", "none"):
        raise ValueError(f"Geçersiz nicemleme kipi: {requested!r}")
    if device != "cuda":
        if req in ("4bit", "8bit"):
            raise RuntimeError(
                f"{req} bitsandbytes nicemlemesi yalnızca CUDA GPU üzerinde desteklenir; "
                f"mevcut cihaz={device!r}. macOS/MPS/CPU için quantization.mode='auto' veya 'none' kullanın."
            )
        return "none"
    if req != "auto":
        return req
    hw = detect_hardware()
    vram = hw.get("cuda_vram_gib") or 0.0
    return "4bit" if vram < 24.0 else "none"


class VLMBackend(Protocol):
    """Tüm VLM arka uçlarının (gerçek LLaVA-LE veya Mock) ortak arayüzü."""

    model_version: str
    device: str
    backend_name: str

    def generate(
        self,
        image: Image.Image | None,
        prompt: str,
        *,
        max_new_tokens: int = 512,
        do_sample: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> str:
        ...

    def unload(self) -> None:
        ...


_MOCK_CANDIDATE_RE = re.compile(
    r"id=\d+\s+x=([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+"
    r"y=([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+"
    r"r=([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
)


class MockVLMBackend:
    """GPU gerektirmeyen, deterministik test ve yerel geliştirme arka ucu.

    Prompt içinde geometrik aday metni varsa onu kullanır; yoksa deterministik
    örnek kraterler döndürür. ``fail_first_n`` ile yeniden sorgulama (M12) test edilebilir.
    """

    def __init__(
        self,
        model_version: str = "mock-llava-le-v1",
        *,
        fail_first_n: int = 0,
    ) -> None:
        self.model_version = model_version
        self.device = "cpu"
        self.backend_name = "mock"
        self._fail_remaining = int(fail_first_n)
        self.call_count = 0

    def _detect_question_from_prompt(self, prompt: str) -> str:
        if "Task (Count)" in prompt or "Görev (Sayım)" in prompt:
            return "count"
        if "Task (Location and Radius)" in prompt or "Görev (Konum ve Yarıçap)" in prompt:
            return "location"
        if "Task (Size)" in prompt or "Görev (Boyut)" in prompt:
            return "size"
        if "Task (Morphological Description)" in prompt or "Görev (Morfolojik Açıklama)" in prompt:
            return "morphology"
        for q in QUESTION_TYPES:
            if q in prompt.lower():
                return q
        return "morphology"

    def _extract_candidates(self, prompt: str) -> list[dict[str, float]]:
        craters = [
            {"x": float(m.group(1)), "y": float(m.group(2)), "r": float(m.group(3))}
            for m in _MOCK_CANDIDATE_RE.finditer(prompt)
        ]
        if craters or "Candidate count: 0" in prompt or "Aday sayısı: 0" in prompt:
            return craters
        # Geometri metni olmayan koşullar (B0, B1) için deterministik örnek çıktı
        return [
            {"x": 0.32, "y": 0.41, "r": 0.09},
            {"x": 0.68, "y": 0.55, "r": 0.05},
        ]

    def generate(
        self,
        image: Image.Image | None,
        prompt: str,
        *,
        max_new_tokens: int = 512,
        do_sample: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> str:
        _ = (image, max_new_tokens, do_sample, temperature, top_p)
        self.call_count += 1
        if self._fail_remaining > 0:
            self._fail_remaining -= 1
            return "Üzgünüm, geçerli JSON üretemedim."

        question = self._detect_question_from_prompt(prompt)
        craters = self._extract_candidates(prompt)
        if question == "count":
            return json.dumps({"sayi": len(craters)}, ensure_ascii=False)
        if question == "location":
            return json.dumps({"craters": craters}, ensure_ascii=False)
        if question == "size":
            largest = sorted(craters, key=lambda c: -c["r"])[:3]
            return json.dumps({"craters": largest}, ensure_ascii=False)
        return (
            f"Görüntüde yaklaşık {len(craters)} krater gözlemlenmektedir. "
            "Krater kenarları orta düzeyde belirgin olup bazı bölgelerde küçük ve örtüşen çukurlar seçilmektedir."
        )

    def unload(self) -> None:
        return None


class HuggingFaceLlavaBackend:
    """Hugging Face ``LlavaForConditionalGeneration`` tabanlı gerçek VLM arka ucu.

    macOS (MPS / CPU) ve CUDA (4-bit/8-bit/fp16) üzerinde tek arayüzle çalışır.
    """

    def __init__(self, config: ModelConfig) -> None:
        import torch
        from transformers import AutoProcessor, LlavaForConditionalGeneration

        self.config = config
        self.model_version = config.model_version
        self.backend_name = "hf_llava"
        self.device = resolve_device(config.device)
        self.quantization_mode = resolve_quantization_mode(config.quantization.mode, self.device)

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        if config.dtype == "auto":
            torch_dtype = torch.float16 if self.device in ("cuda", "mps") else torch.float32
        elif config.dtype in dtype_map:
            torch_dtype = dtype_map[config.dtype]
        else:
            raise ValueError(f"Desteklenmeyen dtype: {config.dtype!r}")

        load_kwargs: dict[str, Any] = {
            "low_cpu_mem_usage": True,
        }
        if config.revision:
            load_kwargs["revision"] = config.revision

        if self.quantization_mode in ("4bit", "8bit"):
            from transformers import BitsAndBytesConfig

            compute_dtype = dtype_map.get(config.quantization.bnb_4bit_compute_dtype, torch.float16)
            if self.quantization_mode == "4bit":
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type=config.quantization.bnb_4bit_quant_type,
                    bnb_4bit_use_double_quant=config.quantization.bnb_4bit_use_double_quant,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
            else:
                load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            load_kwargs["device_map"] = "auto"
            if config.quantization.enable_cpu_offload and config.quantization.max_memory_gpu_gib:
                load_kwargs["max_memory"] = {
                    0: f"{config.quantization.max_memory_gpu_gib}GiB",
                    "cpu": "40GiB",
                }
        else:
            load_kwargs["torch_dtype"] = torch_dtype

        self.processor = AutoProcessor.from_pretrained(
            config.model_id,
            revision=config.revision,
        )
        self.model = LlavaForConditionalGeneration.from_pretrained(
            config.model_id,
            **load_kwargs,
        )
        if "device_map" not in load_kwargs:
            self.model.to(self.device)
        self.model.eval()
        self._torch = torch

    def _format_prompt(self, prompt: str, has_image: bool) -> str:
        if has_image:
            return f"USER: <image>\n{prompt}\nASSISTANT:"
        return f"USER: {prompt}\nASSISTANT:"

    def generate(
        self,
        image: Image.Image | None,
        prompt: str,
        *,
        max_new_tokens: int = 512,
        do_sample: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> str:
        formatted = self._format_prompt(prompt, has_image=image is not None)
        if image is not None:
            rgb_image = image.convert("RGB")
            inputs = self.processor(text=formatted, images=rgb_image, return_tensors="pt")
        else:
            inputs = self.processor(text=formatted, return_tensors="pt")

        target_device = next(self.model.parameters()).device
        inputs = {
            k: v.to(target_device) if hasattr(v, "to") else v
            for k, v in inputs.items()
        }

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)

        with self._torch.inference_mode():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[:, prompt_len:]
        decoded = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
        return decoded[0].strip() if decoded else ""

    def unload(self) -> None:
        del self.model
        del self.processor
        gc.collect()
        if self.device == "cuda" and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
        elif self.device == "mps" and hasattr(self._torch, "mps"):
            self._torch.mps.empty_cache()


def load_vlm(config: ModelConfig) -> VLMBackend:
    """Yapılandırmaya göre ``MockVLMBackend`` veya ``HuggingFaceLlavaBackend`` yükler."""
    backend = config.backend.strip().lower()
    if backend == "mock":
        return MockVLMBackend(model_version=config.model_version)
    if backend == "hf_llava":
        return HuggingFaceLlavaBackend(config)
    raise ValueError(f"Desteklenmeyen VLM arka ucu: {config.backend!r}. Beklenen: 'hf_llava' | 'mock'.")
