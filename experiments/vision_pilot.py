"""Pilot B0–B3, B3-T girdilerini ve doğrudan K1 çıktılarını kaydeder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from PIL import Image

from experiments.conditions import build_condition_input, build_k1_outputs
from src.dataset.annotation_utils import load_records
from src.dataset.loader import iter_split, load_image, load_manifest
from src.evaluation.run_evaluation import evaluate_k1
from src.vision.multiscale_crop import MosaicConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/metadata/dataset_manifest.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/detector.yaml"))
    parser.add_argument("--geometry", type=Path, default=Path("results/geometry/pilot"))
    parser.add_argument("--unfiltered-hough", type=Path, help="B2 için kenar eşiği uygulanmamış Hough kayıtları.")
    parser.add_argument("--out", type=Path, default=Path("results/dedektor_gelistirme/vision_pilot"))
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    mosaic_config = MosaicConfig(**settings["multiscale"])
    images = dict(iter_split(load_manifest(args.manifest), "pilot"))
    sources = {
        source: load_records(args.geometry / f"{source}.json")
        for source in ("oracle", "hough", "corrupted")
    }
    if not images:
        parser.error("Manifestte pilot görüntü yok.")
    for source, records in sources.items():
        if records.keys() != images.keys() or any(r["geometry_source"] != source for r in records.values()):
            parser.error(f"{source} kayıtları pilot manifestiyle uyuşmuyor.")
    if args.unfiltered_hough is not None:
        unfiltered = load_records(args.unfiltered_hough)
        if unfiltered.keys() != images.keys() or any(r["geometry_source"] != "hough" for r in unfiltered.values()):
            parser.error("Filtrelenmemiş Hough kayıtları pilot manifestiyle uyuşmuyor.")
        sources["hough_unfiltered"] = unfiltered

    extra_conditions = {"hough": ("B1", "B2", "B3", "B3-T"), "hough_unfiltered": ("B2",)}
    k1 = []
    input_count = 0
    for image_id, path in images.items():
        image = load_image(path, mode="RGB")
        baseline = args.out / "B0" / image_id
        baseline.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(baseline / "image.png")
        input_count += 1
        for source, records in sources.items():
            conditions = extra_conditions.get(source, ("B1", "B2", "B3"))
            for condition in conditions:
                inputs = build_condition_input(condition, image, records[image_id], mosaic_config)
                directory = args.out / condition / source / image_id
                directory.mkdir(parents=True, exist_ok=True)
                inputs.image.save(directory / "image.png")
                if inputs.geometry_text is not None:
                    (directory / "geometry.txt").write_text(inputs.geometry_text, encoding="utf-8")
                if inputs.mosaic_transforms is not None:
                    (directory / "transforms.json").write_text(
                        json.dumps(inputs.mosaic_transforms, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8",
                    )
                input_count += 1
        k1.append(build_k1_outputs(sources["hough"][image_id]))
    (args.out / "k1.json").write_text(json.dumps(k1, indent=2) + "\n", encoding="utf-8")
    scores, subgroups = evaluate_k1(sources["oracle"], sources["hough"])
    scores.to_csv(args.out / "k1_metrics.csv", index=False)
    subgroups.to_csv(args.out / "k1_subgroups.csv", index=False)
    print(f"{input_count} koşul girdisi ve {len(k1)} K1 kaydı üretildi: {args.out}")


if __name__ == "__main__":
    main()
