"""Repeat frozen crater-detector profiles on the original and additional images."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from src.dataset.annotation_utils import build_geometry_record, craters_to_pixels, from_labelme, load_records
from src.dataset.import_yolo import read_yolo_file
from src.dataset.loader import iter_split, load_manifest
from src.evaluation.matching import match_iou
from src.vision.crater_detector import detect_preprocessed, load_hough_profiles
from src.vision.preprocessing import PreprocessingConfig, preprocess_image


def image_sets():
    data = Path("data")
    manifest = load_manifest(data / "metadata/dataset_manifest.csv")
    original = load_records(data / "annotations/annotations.json")
    yield "lucid_original", "test", [
        (path, original[image_id]) for image_id, path in iter_split(manifest, "test")
    ]
    pilot = []
    for image_id, path in iter_split(manifest, "pilot"):
        label = data / "annotations/labelme_pilot" / f"{image_id}.json"
        record = from_labelme(json.loads(label.read_text(encoding="utf-8")), image_id=image_id)
        circles = craters_to_pixels(record)
        pilot.append((path, build_geometry_record(
            image_id, record["width"], record["height"], circles[circles[:, 2] >= 4], "oracle"
        )))
    yield "lucid_pilot", "pilot", pilot
    extra = data / "ek_veri"
    for source in ("el_etiketli", "robbins"):
        root = extra / "hazir_veri" / source
        for folder in sorted((root / "images").iterdir()):
            labels = root / "labels" / folder.name
            yield source, folder.name, [
                (path, labels / (path.stem + ".txt")) for path in sorted(folder.glob("*.jpg"))
            ]
    for part in ("parca_1", "parca_2"):
        yield "lucid_ek", part, [(path, None) for path in sorted((extra / part).glob("*.png"))]


def load_profiles():
    profiles = {}
    preprocessing = []
    for name in ("detector_pilot_v3", "detector_final"):
        settings = yaml.safe_load(Path(f"configs/{name}.yaml").read_text(encoding="utf-8"))
        preprocessing.append(PreprocessingConfig(**settings["preprocessing"]))
        _, configs = load_hough_profiles(settings["hough"])
        profiles.update(configs)
    if preprocessing[0] != preprocessing[1]:
        raise ValueError("The two configurations must use the same preprocessing.")
    return preprocessing[0], profiles


def evaluate_image(item, preprocessing, profiles):
    path, labels = item
    stages = preprocess_image(path, preprocessing, size=(224, 224) if path.suffix == ".jpg" else None)
    height, width = stages["gray"].shape
    if isinstance(labels, Path):
        circles = read_yolo_file(labels, width, height, ["crater"])
        labels = build_geometry_record(path.stem, width, height, circles, "oracle")
    reference = craters_to_pixels(labels) if labels is not None else None
    rows = []
    hough_cache = {}
    for name, config in profiles.items():
        record = detect_preprocessed(path.stem, stages, preprocessing, config, hough_cache=hough_cache)
        predicted = craters_to_pixels(record)
        row = {"image": path.name, "profile": name, "candidates": len(predicted)}
        if reference is not None:
            match = match_iou(predicted, reference, 0.5)
            radii = reference[:, 2]
            matched = np.zeros(len(reference), dtype=bool)
            matched[[index for _, index in match.pairs]] = True
            row.update(
                reference=len(reference), tp=match.tp, fp=match.fp, fn=match.fn,
                count_error=abs(len(predicted) - len(reference)),
                small_ref=int((radii < 8).sum()), small_tp=int(((radii < 8) & matched).sum()),
                large_ref=int((radii > 16).sum()), large_tp=int(((radii > 16) & matched).sum()),
                beyond_radius_ref=int((radii > 55).sum()),
            )
        row["circles_px"] = json.dumps(predicted.round(4).tolist(), separators=(",", ":"))
        rows.append(row)
    return rows


def summarize(frame, group_columns):
    sums = frame.groupby(group_columns, sort=False).agg(
        images=("image", "size"), candidates=("candidates", "sum"),
        zero_candidates=("candidates", lambda values: (values == 0).sum()),
    )
    sums["candidates_per_image"] = sums.candidates / sums.images
    labeled = frame.dropna(subset=["reference"])
    scores = labeled.groupby(group_columns, sort=False).agg(
        reference=("reference", "sum"), tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"),
        count_mae=("count_error", "mean"), large_ref=("large_ref", "sum"),
        large_tp=("large_tp", "sum"), small_ref=("small_ref", "sum"),
        small_tp=("small_tp", "sum"), beyond_radius_ref=("beyond_radius_ref", "sum"),
    )
    scores["precision"] = scores.tp / (scores.tp + scores.fp)
    scores["recall"] = scores.tp / scores.reference
    scores["f1"] = 2 * scores.tp / (2 * scores.tp + scores.fp + scores.fn)
    return sums.join(scores).reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/external_filter_comparison"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Only process this many images per split for a trial.")
    parser.add_argument("--profile", action="append")
    args = parser.parse_args()
    preprocessing, profiles = load_profiles()
    names = args.profile or ["v2", "v2_radial", "broad_edges_only", "unfiltered", "pilot_v3", "broader_radial"]
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive")
    if any(name not in profiles for name in names):
        parser.error("Choose profiles from: " + ", ".join(profiles))
    profiles = {name: profiles[name] for name in names}
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    outputs = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for source, split, images in image_sets():
            images = list(islice(images, args.limit))
            rows = []
            for count, metrics in enumerate(
                executor.map(lambda item: evaluate_image(item, preprocessing, profiles), images), 1
            ):
                rows.extend(metrics)
                if count % 50 == 0 or count == len(images):
                    print(f"{source}/{split} {count}/{len(images)}", flush=True)
            frame = pd.DataFrame(rows).assign(source=source, split=split)
            frame.to_csv(args.out / f"{source}_{split}.csv", index=False)
            outputs.append(frame.drop(columns="circles_px"))
    frame = pd.concat(outputs, ignore_index=True)
    summarize(frame, ["source", "split", "profile"]).to_csv(args.out / "by_split.csv", index=False)
    summarize(frame, ["source", "profile"]).to_csv(args.out / "comparison.csv", index=False)


if __name__ == "__main__":
    main()

