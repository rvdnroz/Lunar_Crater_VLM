"""Trace pilot reference craters through Hough proposal generation and filtering."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from src.dataset.annotation_utils import craters_to_pixels, load_records
from src.dataset.loader import iter_split, load_manifest
from src.evaluation.circle_iou import pairwise_iou
from src.evaluation.matching import match_iou
from src.vision.crater_detector import (
    detect_preprocessed, edge_confidence, load_hough_profiles, radial_gradient_support,
)
from src.vision.preprocessing import PreprocessingConfig, preprocess_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/detector_ring_pilot.yaml"))
    parser.add_argument("--profile", default="hough_only")
    parser.add_argument("--oracle", type=Path, default=Path("results/dedektor_gelistirme/ring_pilot/hough/oracle.json"))
    parser.add_argument("--compare", type=Path, help="Geometry records for a second detector profile.")
    parser.add_argument("--out", type=Path, default=Path("results/dedektor_gelistirme/ring_pilot/reference_trace.csv"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    preprocessing = PreprocessingConfig(**cfg["preprocessing"])
    _, profiles = load_hough_profiles(cfg["hough"])
    baseline = profiles[args.profile]
    if baseline.ring or baseline.recovery_ring or baseline.large_ring or baseline.min_interior_contrast_ratio:
        parser.error("Select a Hough-only profile without interior contrast filtering.")
    raw = replace(
        baseline, min_edge_confidence=0, min_radial_support=0,
        large_radius_radial_support=None, duplicate_iou=1,
    )
    edge_only = replace(raw, min_edge_confidence=baseline.min_edge_confidence)
    radial_only = replace(baseline, duplicate_iou=1)
    oracle = load_records(args.oracle)
    images = dict(iter_split(load_manifest("data/metadata/dataset_manifest.csv"), "pilot"))
    if not images or images.keys() != oracle.keys():
        parser.error("Pilot manifest and oracle image IDs must match.")
    comparison = load_records(args.compare) if args.compare is not None else None
    if comparison is not None and comparison.keys() != images.keys():
        parser.error("Comparison records must cover the pilot image IDs.")
    cv2.setNumThreads(1)
    rows = []
    for image_id, path in images.items():
        stages = preprocess_image(path, preprocessing)
        gray = stages["gray"]
        edges = stages.get("scoring_edges", stages["edges"])
        references = craters_to_pixels(oracle[image_id])
        predictions = [
            craters_to_pixels(detect_preprocessed(image_id, stages, preprocessing, profile))
            for profile in (raw, edge_only, radial_only, baseline)
        ]
        before, after_edge, after_radial = [
            pairwise_iou(circles, references).max(axis=0, initial=0) for circles in predictions[:3]
        ]
        matched = np.zeros(len(references), dtype=bool)
        for _, reference_index in match_iou(predictions[-1], references).pairs:
            matched[reference_index] = True
        comparison_matches = set()
        if comparison is not None:
            comparison_circles = craters_to_pixels(comparison[image_id])
            comparison_matches = {j for _, j in match_iou(comparison_circles, references).pairs}
        status = np.select(
            [matched, before < 0.2, before < 0.5, after_edge < 0.5, after_radial < 0.5],
            ["matched", "no_nearby_proposal", "proposal_below_iou", "edge_filter", "radial_filter"],
            default="deduplication_or_assignment",
        )
        oracle_edge = edge_confidence(references, edges, baseline.edge_tolerance_px)
        oracle_radial = radial_gradient_support(references, gray)
        height, width = gray.shape
        for i, (x, y, radius) in enumerate(references):
            radial_threshold = baseline.min_radial_support
            if baseline.large_radius_radial_support is not None:
                cutoff, support = baseline.large_radius_radial_support
                if radius >= cutoff:
                    radial_threshold = support
            rows.append({
                "image_id": image_id, "reference_id": oracle[image_id]["craters"][i]["id"],
                "x_px": x, "y_px": y, "radius_px": radius,
                "clipped": x - radius < 0 or y - radius < 0 or x + radius >= width or y + radius >= height,
                "in_radius_range": baseline.min_radius_px <= radius <= baseline.max_radius_px,
                "best_raw_iou": before[i], "best_edge_iou": after_edge[i],
                "best_radial_iou": after_radial[i], "outcome": status[i],
                "reference_edge_support": oracle_edge[i], "reference_radial_support": oracle_radial[i],
                "reference_passes_filters": (
                    oracle_edge[i] >= baseline.min_edge_confidence and oracle_radial[i] >= radial_threshold
                ),
            })
            if comparison is not None:
                rows[-1]["comparison_match"] = i in comparison_matches
    frame = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(frame["outcome"].value_counts().to_string())


if __name__ == "__main__":
    main()
