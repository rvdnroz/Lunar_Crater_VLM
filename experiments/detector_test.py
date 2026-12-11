"""Evaluate frozen detector profiles against the existing test oracle."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2
import pandas as pd
import yaml

from src.dataset.annotation_utils import load_records, save_records
from src.dataset.loader import iter_split, load_manifest
from src.evaluation.metrics import evaluate_geometry_record, summarize
from src.vision.crater_detector import detect_preprocessed, load_hough_profiles
from src.vision.preprocessing import PreprocessingConfig, preprocess_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/detector_final.yaml"))
    parser.add_argument("--manifest", type=Path, default=Path("data/metadata/dataset_manifest.csv"))
    parser.add_argument("--oracle", type=Path, default=Path("data/annotations/annotations.json"))
    parser.add_argument("--profile", action="append", help="Repeat to compare frozen profiles.")
    parser.add_argument("--out", type=Path, default=Path("results/final_detector/test"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    preprocessing = PreprocessingConfig(**settings["preprocessing"])
    selected, profiles = load_hough_profiles(settings["hough"])
    names = list(dict.fromkeys(args.profile or [selected]))
    if args.workers < 1 or any(name not in profiles for name in names):
        parser.error("Use a positive worker count and profiles from the config.")
    oracle = load_records(args.oracle)
    images = list(iter_split(load_manifest(args.manifest), "test"))
    if not images or any(image_id not in oracle or not path.is_file() for image_id, path in images):
        parser.error("A test image or its oracle record is missing.")
    cv2.setNumThreads(1)

    def evaluate(item):
        image_id, path = item
        stages = preprocess_image(path, preprocessing)
        predictions = [
            detect_preprocessed(image_id, stages, preprocessing, profiles[name]) for name in names
        ]
        return [
            (name, record, evaluate_geometry_record(pred_record=record, ref_record=oracle[image_id]))
            for name, record in zip(names, predictions)
        ]

    results = {name: [] for name in names}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for count, rows in enumerate(executor.map(evaluate, images), start=1):
            for name, record, metrics in rows:
                results[name].append((record, metrics))
            if count % 25 == 0:
                print(f"Test images evaluated: {count}/{len(images)}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for name, result in results.items():
        predictions, metrics = zip(*result)
        frame = pd.DataFrame(metrics)
        frame.to_csv(args.out / f"{name}_metrics.csv", index=False)
        summaries.append({
            "profile": name, **summarize(frame),
            **{key: int(frame[key].sum()) for key in ("tp", "fp", "fn")},
        })
        save_records(
            predictions, args.out / f"{name}.json", split="test", opencv_version=cv2.__version__,
            hough=asdict(profiles[name]), preprocessing=asdict(preprocessing),
        )
    comparison = pd.DataFrame(summaries)
    comparison.to_csv(args.out / "comparison.csv", index=False)
    print(comparison[["profile", "tp", "fp", "fn", "micro_f1", "count_mae"]].to_string(index=False))


if __name__ == "__main__":
    main()
