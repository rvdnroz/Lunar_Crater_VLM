"""Qwen3-VL arka ucu (ek deney). Mevcut LLaVA koduna dokunmaz; ``VLMBackend`` arayüzünü sağlar."""

from __future__ import annotations

import gc

from PIL import Image

from src.vlm.model_loader import ModelConfig


class QwenVLBackend:
    def __init__(self, config: ModelConfig) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        self._torch = torch
        self.model_version = config.model_version
        self.backend_name = "hf_qwen3_vl"
        self.device = "cuda"
        q = config.quantization
        self.processor = AutoProcessor.from_pretrained(config.model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            config.model_id,
            device_map={"": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=q.bnb_4bit_quant_type,
                bnb_4bit_use_double_quant=q.bnb_4bit_use_double_quant,
                bnb_4bit_compute_dtype=getattr(torch, q.bnb_4bit_compute_dtype),
            ),
        )
        self.model.eval()

    def generate(self, image: Image.Image | None, prompt: str, *, max_new_tokens: int = 512,
                 do_sample: bool = False, temperature: float = 0.0, top_p: float = 1.0) -> str:
        content = [{"type": "text", "text": prompt}]
        if image is not None:
            content.insert(0, {"type": "image", "image": image.convert("RGB")})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt",
        ).to(self.model.device)
        kwargs = {"max_new_tokens": int(max_new_tokens), "do_sample": bool(do_sample)}
        if do_sample:
            kwargs.update(temperature=float(temperature), top_p=float(top_p))
        else:
            kwargs.update(temperature=None, top_p=None, top_k=None)
        with self._torch.inference_mode():
            out = self.model.generate(**inputs, **kwargs)
        new = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new, skip_special_tokens=True)[0].strip()

    def unload(self) -> None:
        del self.model, self.processor
        gc.collect()
        self._torch.cuda.empty_cache()
