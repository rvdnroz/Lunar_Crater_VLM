"""Pilot görüntülerde kontrast, kenar ve morfoloji adımları (V01–V05)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from src.dataset.loader import iter_split, load_image, load_manifest


@dataclass(frozen=True)
class PreprocessingConfig:
    clahe_clip_limit: float
    clahe_tile_grid_size: int
    gaussian_kernel_size: int
    gaussian_sigma: float
    canny_low: int
    canny_high: int
    morphology_kernel_size: int
    morphology_stage: str
    detection_scale: float = 1

    def __post_init__(self) -> None:
        if type(self.detection_scale) not in (int, float) or not np.isfinite(self.detection_scale) or self.detection_scale < 1:
            raise ValueError("Algılama ölçeği pozitif bir tam sayı olmalı.")
        if not np.isfinite(self.clahe_clip_limit) or self.clahe_clip_limit <= 0:
            raise ValueError("CLAHE clip limit pozitif ve sonlu olmalı.")
        if type(self.clahe_tile_grid_size) is not int or self.clahe_tile_grid_size < 1:
            raise ValueError("CLAHE ızgara boyutu pozitif bir tam sayı olmalı.")
        for size in (self.gaussian_kernel_size, self.morphology_kernel_size):
            if type(size) is not int or size < 1 or size % 2 == 0:
                raise ValueError("Çekirdek boyutları pozitif tek tam sayı olmalı.")
        if not np.isfinite(self.gaussian_sigma) or self.gaussian_sigma < 0:
            raise ValueError("Gauss sigma negatif olamaz ve sonlu olmalı.")
        if not 0 <= self.canny_low < self.canny_high <= 255:
            raise ValueError("Canny eşikleri 0 <= alt < üst <= 255 koşulunu sağlamalı.")
        if self.morphology_stage not in ("before_canny", "after_canny"):
            raise ValueError("Morfoloji aşaması before_canny veya after_canny olmalı.")


def preprocess_image(
    path: str | Path,
    config: PreprocessingConfig,
    *,
    size: tuple[int, int] | None = None,
) -> dict[str, np.ndarray]:
    """Görüntüyü ortak okuyucuyla açar ve adımları işlem sırasıyla döndürür."""
    gray = load_image(path)
    if size is not None and gray.shape[::-1] != size:
        interpolation = cv2.INTER_AREA if all(a <= b for a, b in zip(size, gray.shape[::-1])) else cv2.INTER_CUBIC
        gray = cv2.resize(gray, size, interpolation=interpolation)
    scale = config.detection_scale
    working_gray = gray
    if scale > 1:
        working_gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    grid = (config.clahe_tile_grid_size,) * 2
    clahe = cv2.createCLAHE(clipLimit=config.clahe_clip_limit, tileGridSize=grid)
    contrast = clahe.apply(working_gray)
    gaussian_size = (config.gaussian_kernel_size,) * 2
    denoised = cv2.GaussianBlur(contrast, gaussian_size, config.gaussian_sigma)
    morphology_size = (config.morphology_kernel_size,) * 2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, morphology_size)
    stages = {"gray": gray, "contrast": contrast, "denoised": denoised}
    canny_input = denoised
    if config.morphology_stage == "before_canny":
        canny_input = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, kernel)
        stages["closed"] = canny_input
    edges = cv2.Canny(canny_input, config.canny_low, config.canny_high, L2gradient=True)
    stages["edges"] = edges
    if config.morphology_stage == "after_canny":
        stages["closed"] = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    if scale > 1:
        # Score circumference support in native pixels, with the native tolerance.
        native_input = cv2.resize(canny_input, (gray.shape[1], gray.shape[0]))
        stages["scoring_edges"] = cv2.Canny(
            native_input, config.canny_low, config.canny_high, L2gradient=True
        )
    return stages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/metadata/dataset_manifest.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/detector.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results/dedektor_gelistirme/preprocessing/pilot"))
    parser.add_argument("--image-id", help="Yalnızca belirtilen pilot görüntüyü işle.")
    parser.add_argument("--morphology-stage", choices=("before_canny", "after_canny"))
    args = parser.parse_args()
    try:
        settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        config = PreprocessingConfig(**settings["preprocessing"])
        if args.morphology_stage is not None:
            config = replace(config, morphology_stage=args.morphology_stage)
        manifest = load_manifest(args.manifest)
        images = list(iter_split(manifest, "pilot"))
        if args.image_id is not None:
            images = [(image_id, path) for image_id, path in images if image_id == args.image_id]
        if not images:
            raise ValueError("Manifestte eşleşen pilot görüntü yok.")
        missing = [str(path) for _, path in images if not path.is_file()]
        if missing:
            raise ValueError("Pilot görüntüler eksik:\n" + "\n".join(missing))
        for image_id, path in images:
            stages = preprocess_image(path, config)
            output = args.out / image_id
            output.mkdir(parents=True, exist_ok=True)
            files = {}
            for name, image in stages.items():
                filename = f"{name}.png"
                Image.fromarray(image).save(output / filename)
                files[name] = filename
            height, width = stages["gray"].shape
            metadata = {
                "image_id": image_id,
                "source": path.as_posix(),
                "width": width,
                "height": height,
                "opencv_version": cv2.__version__,
                "parameters": asdict(config),
                "canny_l2_gradient": True,
                "morphology": {"operation": "close", "kernel": "ellipse"},
                "stage_order": list(stages),
                "stages": files,
            }
            (output / "parameters.json").write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
    except (OSError, TypeError, ValueError, KeyError, yaml.YAMLError, cv2.error) as error:
        parser.error(str(error))
    print(f"{len(images)} pilot görüntü işlendi. Çıktı: {args.out}")


if __name__ == "__main__":
    main()
