"""Üç Hough profilini yalnızca etiketli pilot görüntülerde karşılaştırır."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from src.dataset.annotation_utils import craters_to_pixels, from_labelme, save_records
from src.dataset.loader import iter_split, load_manifest
from src.evaluation.matching import match_iou
from src.evaluation.metrics import crater_subgroups, evaluate_geometry_record, summarize
from src.vision.crater_detector import detect_preprocessed, load_hough_profiles
from src.vision.preprocessing import PreprocessingConfig, preprocess_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/metadata/dataset_manifest.csv"))
    parser.add_argument("--split", choices=("pilot", "development", "validation"), default="pilot")
    parser.add_argument("--labels", type=Path, default=Path("data/annotations/labelme_pilot"))
    parser.add_argument("--config", type=Path, default=Path("configs/detector.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results/dedektor_gelistirme/hough_pilot"))
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    preprocessing = PreprocessingConfig(**settings["preprocessing"])
    _, configs = load_hough_profiles(settings["hough"])
    cv2.setNumThreads(1)
    images = list(iter_split(load_manifest(args.manifest), args.split))
    if not images or len(configs) < 3:
        parser.error("Seçilen kümede en az bir görüntü ve en az üç profil gerekli.")
    records = {name: [] for name in configs}
    references = []
    metrics = {name: [] for name in configs}
    cases = []
    for image_id, path in images:
        label_path = args.labels / f"{image_id}.json"
        if not path.is_file() or not label_path.is_file():
            parser.error(f"Pilot görüntü veya etiket eksik: {path}, {label_path}")
        labels = json.loads(label_path.read_text(encoding="utf-8"))
        reference = from_labelme(labels, image_id=image_id)
        uncertain = from_labelme(labels, image_id=image_id, label="crater_uncertain")
        ref_px = craters_to_pixels(reference)
        # Nihai etiketleme protokolündeki 8 px alt sınırı pilotta da uygula.
        reference["craters"] = [
            crater for crater, circle in zip(reference["craters"], ref_px) if circle[2] >= 4
        ]
        reference["crater_count"] = len(reference["craters"])
        references.append(reference)
        ref_px = craters_to_pixels(reference)
        uncertain_px = craters_to_pixels(uncertain)
        subgroups = crater_subgroups(ref_px)
        stages = preprocess_image(path, preprocessing)
        if stages["gray"].shape != (reference["height"], reference["width"]):
            parser.error(f"Etiket boyutu görüntüyle uyuşmuyor: {image_id}")
        for name, config in configs.items():
            prediction = detect_preprocessed(image_id, stages, preprocessing, config)
            records[name].append(prediction)
            pred_px = craters_to_pixels(prediction)
            match = match_iou(pred_px, ref_px)
            uncertain_match = match_iou(pred_px[match.unmatched_pred], uncertain_px)
            row = evaluate_geometry_record(pred_record=prediction, ref_record=reference)
            center_errors = [float(np.linalg.norm(pred_px[p, :2] - ref_px[r, :2])) for p, r in match.pairs]
            row["center_error_sum_px"] = sum(center_errors)
            row["small_tp"] = sum(bool(subgroups["small"][r]) for _, r in match.pairs)
            row["small_refs"] = int(subgroups["small"].sum())
            metrics[name].append(row)
            for index, (x, y, radius) in enumerate(ref_px):
                cases.append({
                    "profile": name, "image_id": image_id, "kind": "reference",
                    "x_px": x, "y_px": y, "r_px": radius,
                    "matched": index not in match.unmatched_ref,
                    "small": bool(subgroups["small"][index]),
                    "overlapping": bool(subgroups["overlapping"][index]),
                })
            for index, (x, y, radius) in enumerate(uncertain_px):
                cases.append({
                    "profile": name, "image_id": image_id, "kind": "uncertain",
                    "x_px": x, "y_px": y, "r_px": radius,
                    "matched": index not in uncertain_match.unmatched_ref,
                })
            for index in match.unmatched_pred:
                x, y, radius = pred_px[index]
                cases.append({
                    "profile": name, "image_id": image_id, "kind": "unmatched_prediction",
                    "x_px": x, "y_px": y, "r_px": radius, "matched": False,
                    "edge_confidence": prediction["craters"][index]["edge_confidence"],
                })

    args.out.mkdir(parents=True, exist_ok=True)
    save_records(references, args.out / "oracle.json")
    summaries = []
    for name, rows in metrics.items():
        frame = pd.DataFrame(rows)
        summary = summarize(frame)
        matches = frame["tp"].sum()
        summary.update(
            tp=int(matches), fp=int(frame["fp"].sum()), fn=int(frame["fn"].sum()),
            total_candidates=int(frame["n_pred"].sum()),
            small_tp=int(frame["small_tp"].sum()),
            small_refs=int(frame["small_refs"].sum()),
        )
        summary["center_error_mean_px"] = (
            frame["center_error_sum_px"].sum() / matches if matches else np.nan
        )
        summaries.append({"profile": name, **summary})
        frame.to_csv(args.out / f"{name}_metrics.csv", index=False)
        save_records(
            records[name], args.out / f"{name}.json", opencv_version=cv2.__version__,
            hough=asdict(configs[name]), preprocessing=asdict(preprocessing),
        )
    ranking = pd.DataFrame(summaries).sort_values(
        ["micro_f1", "center_error_mean_px", "profile"], ascending=[False, True, True]
    )
    ranking.to_csv(args.out / "comparison.csv", index=False)
    pd.DataFrame(cases).to_csv(args.out / "error_cases.csv", index=False)
    print(ranking[["profile", "micro_f1", "center_error_mean_px"]].to_string(index=False))


if __name__ == "__main__":
    main()
