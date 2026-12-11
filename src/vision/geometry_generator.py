"""Ortak geometri kaydından yapılandırılmış metin ve pilot kanıt dosyaları."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import yaml

from src.dataset.annotation_utils import load_records, save_records, validate_geometry_record
from src.dataset.loader import iter_split, load_image, load_manifest
from src.evaluation.metrics import evaluate_geometry_record, summarize
from src.vision.geometry_corruption import CorruptionConfig, corrupt_geometry
from src.vision.visual_marker import mark_geometry


def geometry_text(record: Mapping[str, Any], decimals: int | None = None) -> str:
    """Tüm geometri kaynakları için aynı normalize koordinat gösterimini kullanır.

    ``decimals`` verilmezse eski gösterim (8 anlamlı basamak) korunur.
    """
    validate_geometry_record(record)
    lines = [
        f"Aday sayısı: {record['crater_count']}",
        "Normalize koordinatlar: x = x_px / genişlik, y = y_px / yükseklik, r = r_px / genişlik.",
        "Orijin sol üst köşedir.",
    ]
    spec = ".8g" if decimals is None else f".{decimals}f"
    for crater in record["craters"]:
        x, y, r = (format(crater[k], spec) for k in ("x", "y", "r"))
        lines.append(f"id={crater['id']} x={x} y={y} r={r}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/metadata/dataset_manifest.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/detector.yaml"))
    parser.add_argument("--hough-pilot", type=Path, default=Path("results/dedektor_gelistirme/hough_pilot"))
    parser.add_argument("--out", type=Path, default=Path("results/geometry/pilot"))
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config = CorruptionConfig(**settings["geometry_corruption"])
    profile = settings["hough"]["selected_profile"]
    oracle = load_records(args.hough_pilot / "oracle.json")
    hough_path = args.hough_pilot / f"{profile}.json"
    hough = load_records(hough_path)
    images = dict(iter_split(load_manifest(args.manifest), "pilot"))
    if not images or images.keys() != oracle.keys() or images.keys() != hough.keys():
        parser.error("Oracle ve Hough kayıtları manifestteki pilot kimlikleriyle bire bir eşleşmeli.")
    corrupted = {image_id: corrupt_geometry(oracle[image_id], config) for image_id in images}
    sources = {"oracle": oracle, "hough": hough, "corrupted": corrupted}
    summary = {}
    for source, records in sources.items():
        rows = []
        for image_id, record in records.items():
            if record["geometry_source"] != source:
                parser.error(f"{image_id} için beklenen geometri kaynağı: {source}")
            rows.append(evaluate_geometry_record(pred_record=record, ref_record=oracle[image_id]))
        metrics = summarize(rows)
        summary[source] = {
            "tp": sum(row["tp"] for row in rows),
            "fp": sum(row["fp"] for row in rows),
            "fn": sum(row["fn"] for row in rows),
            "total_candidates": sum(record["crater_count"] for record in records.values()),
            "micro_precision": metrics["micro_precision"],
            "micro_recall": metrics["micro_recall"],
            "micro_f1": metrics["micro_f1"],
        }
    for image_id, path in images.items():
        image = load_image(path, mode="RGB")
        for source, records in sources.items():
            record = records[image_id]
            directory = args.out / source / image_id
            directory.mkdir(parents=True, exist_ok=True)
            mark_geometry(image, record).save(directory / "marked.png")
            (directory / "geometry.txt").write_text(geometry_text(record), encoding="utf-8")
    save_records(
        oracle.values(), args.out / "oracle.json", input_file=str(args.hough_pilot / "oracle.json")
    )
    hough_metadata = json.loads(hough_path.read_text(encoding="utf-8"))
    del hough_metadata["records"], hough_metadata["schema_version"]
    save_records(hough.values(), args.out / "hough.json", profile=profile, **hough_metadata)
    save_records(
        corrupted.values(), args.out / "corrupted.json",
        corruption={
            **asdict(config),
            "rng": "PCG64 with seed and SHA-256 image_id",
            "displacement": "uniform angle and uniform distance relative to reference radius",
            "radius": "uniform multiplier",
            "boundary": "center clipped to image pixel bounds; radius unchanged by clipping",
            "candidate_count": "preserved",
        },
    )
    (args.out / "comparison.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
