"""Evaluate two frozen profiles at three resolutions, with held-out test data."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from experiments.external_filter_comparison import image_sets, load_profiles
from src.dataset.annotation_utils import craters_to_pixels
from src.dataset.import_yolo import read_yolo_file
from src.dataset.loader import image_size
from src.evaluation.circle_iou import pairwise_iou
from src.vision.crater_detector import detect_preprocessed
from src.vision.preprocessing import preprocess_image

RESOLUTIONS = (224, 448, 672)
PROFILES = ("unfiltered", "broader_radial")
THRESHOLDS = (0.25, 0.50, 0.75)
SIZES = ("small", "medium", "large")
COUNTS = ("images", "tp", "fp", "fn", "candidates", "references", "count_error")


def size_codes(circles):
    radius = circles[:, 2]
    return np.where(radius < 8, 0, np.where(radius <= 16, 1, 2))


def metrics(pred, ref):
    overlaps = pairwise_iou(pred, ref)
    pred_idx, ref_idx = linear_sum_assignment(1.0 - overlaps)
    assigned = overlaps[pred_idx, ref_idx]
    max_iou = overlaps.max(axis=0, initial=0)
    pred_sizes, ref_sizes = size_codes(pred), size_codes(ref)
    rows = []
    for threshold in THRESHOLDS:
        accepted = assigned >= threshold
        matched_pred, matched_ref = pred_idx[accepted], ref_idx[accepted]
        remaining_pred = np.ones(len(pred), dtype=bool)
        remaining_ref = np.ones(len(ref), dtype=bool)
        remaining_pred[matched_pred] = False
        remaining_ref[matched_ref] = False
        for code, size in enumerate(SIZES):
            tp = int((ref_sizes[matched_ref] == code).sum())
            fp = int((remaining_pred & (pred_sizes == code)).sum())
            fn = int((remaining_ref & (ref_sizes == code)).sum())
            rows.append(dict(iou=threshold, size=size, images=1, tp=tp, fp=fp, fn=fn,
                             references=tp + fn, candidates=tp + fp, count_error=0))
        tp = len(matched_ref)
        rows.append(dict(iou=threshold, size="all", images=1, tp=tp, fp=len(pred) - tp,
                         fn=len(ref) - tp, references=len(ref), candidates=len(pred),
                         count_error=abs(len(pred) - len(ref))))
        if threshold == 0.50:
            x, y, r = ref.T
            diagnostic = dict(
                references=len(ref), missed=int(remaining_ref.sum()),
                no_candidate_at_025=int((remaining_ref & (max_iou < 0.25)).sum()),
                candidate_025_to_050=int((remaining_ref & (max_iou >= 0.25) & (max_iou < 0.50)).sum()),
                candidate_at_050_unmatched=int((remaining_ref & (max_iou >= 0.50)).sum()),
                missed_outside_search_radius=int((remaining_ref & ((r < 4) | (r > 55))).sum()),
                missed_touching_border=int((remaining_ref & (np.minimum.reduce([x, y, 224-x, 224-y]) <= r)).sum()),
            )
    return rows, diagnostic


def configurations():
    preprocessing, profiles = load_profiles()
    for pixels in RESOLUTIONS:
        scale = pixels / 224
        yield pixels, replace(preprocessing, detection_scale=672 / pixels), {
            name: replace(profiles[name], min_radius_px=round(profiles[name].min_radius_px * scale),
                          max_radius_px=round(profiles[name].max_radius_px * scale),
                          min_distance_px=profiles[name].min_distance_px * scale,
                          edge_tolerance_px=profiles[name].edge_tolerance_px * scale)
            for name in PROFILES
        }


def evaluate(item, *, source, split, settings):
    path, labels = item
    width, height = image_size(path)
    if isinstance(labels, Path):
        ref = np.asarray(read_yolo_file(labels, 224, 224, ["crater"])).reshape(-1, 3)
    elif labels is not None:
        ref = craters_to_pixels(labels)
        ref = ref * np.array([224 / width, 224 / height, 224 / min(width, height)])
    else:
        ref = None
    rows, diagnostics, acquisition = [], [], []
    for pixels, preprocessing, profiles in settings:
        stages = preprocess_image(path, preprocessing, size=(pixels, pixels))
        cache = {}
        for name, config in profiles.items():
            record = detect_preprocessed(path.stem, stages, preprocessing, config, hough_cache=cache)
            pred = craters_to_pixels(record) * (224 / pixels)
            group = dict(source=source, split=split, resolution=pixels, profile=name)
            acquisition.append(dict(**group, image_id=path.stem, native_width=width, native_height=height,
                                    resized_from_smaller=min(width, height) < pixels,
                                    candidates=len(pred), zero_candidates=int(len(pred) == 0)))
            if ref is not None:
                image_rows, diagnostic = metrics(pred, ref)
                rows.extend(dict(**group, image_id=path.stem, **row) for row in image_rows)
                diagnostics.append(dict(**group, image_id=path.stem, **diagnostic))
    return rows, diagnostics, acquisition


def summarize(frame, keys):
    result = frame.groupby(keys, sort=False, as_index=False)[list(COUNTS)].sum()
    result["precision"] = result.tp / (result.tp + result.fp).replace(0, np.nan)
    result["recall"] = result.tp / result.references.replace(0, np.nan)
    result["f1"] = 2 * result.tp / (2 * result.tp + result.fp + result.fn).replace(0, np.nan)
    result["count_mae"] = (result.count_error / result.images).where(result["size"] == "all")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("development", "heldout"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("results/detector_resolution_study"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    freeze = args.out / "development_selection.csv"
    if args.stage == "heldout" and not freeze.is_file():
        parser.error("Complete and freeze the development comparison first.")
    if args.stage == "development" and freeze.exists():
        parser.error("Use a new output directory for another development run.")
    settings = tuple(configurations())
    (args.out / "parameters.json").write_text(json.dumps([
        dict(resolution=pixels, preprocessing=vars(pre), profiles={key: vars(cfg) for key, cfg in profiles.items()})
        for pixels, pre, profiles in settings
    ], indent=2), encoding="utf-8")
    cv2.setNumThreads(1)
    stage_rows, stage_diagnostics, stage_acquisition = [], [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for source, split, items in image_sets():
            development = source in ("el_etiketli", "robbins") and split in ("train", "val")
            if development != (args.stage == "development"):
                continue
            rows, diagnostics, acquisition = [], [], []
            run = partial(evaluate, source=source, split=split, settings=settings)
            for index, (scores, misses, inventory) in enumerate(pool.map(run, items), start=1):
                rows.extend(scores)
                diagnostics.extend(misses)
                acquisition.extend(inventory)
                if index % 100 == 0 or index == len(items):
                    print(f"{source}/{split} {index}/{len(items)}", flush=True)
            if rows:
                pd.DataFrame(rows).to_csv(args.out / f"per_image_{source}_{split}.csv", index=False)
            stage_rows.extend(rows)
            stage_diagnostics.extend(diagnostics)
            stage_acquisition.extend(acquisition)
    keys = ["source", "split", "resolution", "profile", "iou", "size"]
    summary = summarize(pd.DataFrame(stage_rows), keys)
    summary.to_csv(args.out / f"metrics_{args.stage}.csv", index=False)
    counts = pd.DataFrame(stage_acquisition).groupby(keys[:4], as_index=False).agg(
        images=("image_id", "size"), upscaled=("resized_from_smaller", "sum"),
        native_width_min=("native_width", "min"), native_width_max=("native_width", "max"),
        candidates=("candidates", "sum"), zero_candidates=("zero_candidates", "sum"),
    )
    counts.to_csv(args.out / f"acquisition_{args.stage}.csv", index=False)
    diagnostics = pd.DataFrame(stage_diagnostics).drop(columns="image_id")
    diagnostics.groupby(keys[:4], as_index=False).sum().to_csv(
        args.out / f"recall_diagnostics_{args.stage}.csv", index=False
    )
    if args.stage == "development":
        val = summary.query("split == 'val' and iou == 0.50 and size == 'all'")
        ranking = val.groupby(["profile", "resolution"], as_index=False).f1.mean()
        ranking = ranking.rename(columns={"f1": "mean_source_micro_f1"}).sort_values(
            ["profile", "mean_source_micro_f1", "resolution"], ascending=[True, False, True]
        )
        ranking["best_on_validation"] = ~ranking.profile.duplicated()
        ranking.to_csv(freeze, index=False)


if __name__ == "__main__":
    main()
