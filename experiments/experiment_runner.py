"""Toplu VLM deney otomasyonu: 14 çalıştırma + K1 + geometri hazırlığı + checkpoint/resume (M14–M24).

Kullanım örnekleri::

    # 10 pilot görüntüde yerel Mock arka ucu ile uçtan uca doğrulama
    python -m experiments.experiment_runner --split pilot --backend mock

    # Gerçek LLaVA-LE modeliyle (macOS MPS/CPU veya CUDA) yalnızca B0 ve B2-hough
    python -m experiments.experiment_runner --split pilot --runs B0-v1 B2-hough-v1 --backend hf_llava

    # Mevcut kayıtların eksik/hata denetimi (model yüklemeden)
    python -m experiments.experiment_runner --split test --audit-only
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from experiments.checkpoint import (
    JSONLCheckpointStore,
    RecordKey,
    compute_config_hash,
    get_git_commit,
)
from experiments.conditions import build_condition_input, build_k1_outputs
from src.dataset.annotation_utils import load_records, save_records
from src.dataset.loader import iter_split, load_image, load_manifest
from src.vision.crater_detector import detect_image
from src.vision.geometry_corruption import CorruptionConfig, corrupt_geometry
from src.vision.multiscale_crop import MosaicConfig
from src.vlm.inference import run_single_inference
from src.vlm.model_loader import (
    ModelConfig,
    QuantizationConfig,
    VLMBackend,
    detect_hardware,
    load_model_config,
    load_vlm,
)
from src.vlm.prompts import PROMPT_VERSION, normalize_question_type


def ensure_split_geometries(
    *,
    images: Mapping[str, Path],
    oracle_path: Path,
    hough_path: Path,
    corrupted_path: Path,
    detector_config_path: Path,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Bölüm için oracle, hough ve corrupted geometri kayıtlarını yükler; eksikse üretir."""
    oracle = load_records(oracle_path)
    missing_oracle = set(images.keys()) - set(oracle.keys())
    if missing_oracle:
        raise ValueError(
            f"Oracle geometri dosyasında ({oracle_path}) eksik görüntüler var: "
            f"{sorted(missing_oracle)[:5]}"
        )
    oracle = {img_id: oracle[img_id] for img_id in images}

    detector_settings = yaml.safe_load(detector_config_path.read_text(encoding="utf-8"))

    if hough_path.exists():
        hough = load_records(hough_path)
    else:
        hough = {
            img_id: detect_image(img_id, path, detector_config_path)
            for img_id, path in images.items()
        }
        save_records(
            hough.values(),
            hough_path,
            detector_config=str(detector_config_path),
            selected_profile=detector_settings["hough"]["selected_profile"],
        )

    if corrupted_path.exists():
        corrupted = load_records(corrupted_path)
    else:
        corruption_cfg = CorruptionConfig(**detector_settings["geometry_corruption"])
        corrupted = {
            img_id: corrupt_geometry(oracle[img_id], corruption_cfg)
            for img_id in images
        }
        save_records(
            corrupted.values(),
            corrupted_path,
            corruption=asdict(corruption_cfg),
            detector_config=str(detector_config_path),
        )

    return {
        "oracle": oracle,
        "hough": {img_id: hough[img_id] for img_id in images},
        "corrupted": {img_id: corrupted[img_id] for img_id in images},
    }


def _select_runs(all_runs: Sequence[Mapping[str, Any]], requested: Sequence[str] | None) -> list[dict[str, Any]]:
    if not requested:
        return [dict(r) for r in all_runs]
    wanted = set(requested)
    selected = [
        dict(r)
        for r in all_runs
        if r["run_id"] in wanted or r["condition"] in wanted
    ]
    if not selected:
        available = [r["run_id"] for r in all_runs]
        raise ValueError(f"Eşleşen çalıştırma bulunamadı: {requested}. Mevcutlar: {available}")
    return selected


def run_experiments(
    *,
    experiments_config_path: Path = Path("configs/experiments.yaml"),
    model_config_path: Path | None = None,
    split: str = "pilot",
    selected_runs: Sequence[str] | None = None,
    questions: Sequence[str] | None = None,
    limit: int | None = None,
    backend_override: str | None = None,
    model_id_override: str | None = None,
    device_override: str | None = None,
    quantization_override: str | None = None,
    out_dir_override: Path | None = None,
    resume: bool = True,
    retry_failed_only: bool = False,
    skip_k1: bool = False,
    audit_only: bool = False,
    backend_instance: VLMBackend | None = None,
) -> dict[str, Any]:
    """Yapılandırılmış deney matrisini (B0–B3, B3-T, K2 ve K1) uçtan uca yürütür."""
    exp_cfg = yaml.safe_load(experiments_config_path.read_text(encoding="utf-8"))
    if split not in exp_cfg["splits"]:
        raise ValueError(f"Geçersiz split: {split!r}. Seçenekler: {list(exp_cfg['splits'])}")

    split_cfg = exp_cfg["splits"][split]
    detector_cfg_path = Path(exp_cfg["detector_config"])
    detector_settings = yaml.safe_load(detector_cfg_path.read_text(encoding="utf-8"))
    mosaic_config = MosaicConfig(**detector_settings["multiscale"])

    effective_model_cfg_path = model_config_path or Path(exp_cfg["model_config"])
    model_cfg = load_model_config(effective_model_cfg_path)
    if backend_override or model_id_override or device_override or quantization_override:
        quant = QuantizationConfig(
            mode=quantization_override or model_cfg.quantization.mode,
            bnb_4bit_quant_type=model_cfg.quantization.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=model_cfg.quantization.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=model_cfg.quantization.bnb_4bit_compute_dtype,
            enable_cpu_offload=model_cfg.quantization.enable_cpu_offload,
            max_memory_gpu_gib=model_cfg.quantization.max_memory_gpu_gib,
        )
        model_cfg = ModelConfig(
            model_id=model_id_override or model_cfg.model_id,
            model_version=model_cfg.model_version,
            revision=model_cfg.revision,
            backend=backend_override or model_cfg.backend,
            device=device_override or model_cfg.device,
            dtype=model_cfg.dtype,
            quantization=quant,
            generation=model_cfg.generation,
            retry_on_parse_failure=model_cfg.retry_on_parse_failure,
            k2_image_mode=model_cfg.k2_image_mode,
            k2_neutral_size=model_cfg.k2_neutral_size,
            k2_neutral_fill=model_cfg.k2_neutral_fill,
        )

    prompt_version = str(exp_cfg.get("prompt_version", PROMPT_VERSION))
    question_list = [
        normalize_question_type(q)
        for q in (questions or exp_cfg.get("questions", ("count", "location", "size", "morphology")))
    ]
    runs = _select_runs(exp_cfg["runs"], selected_runs)

    manifest = load_manifest(split_cfg["manifest"])
    split_items = list(iter_split(manifest, split_cfg["split_name"]))
    if limit is not None:
        split_items = split_items[: max(0, int(limit))]
    images = dict(split_items)
    if not images:
        raise ValueError(f"Manifestte {split_cfg['split_name']!r} bölümü için görüntü bulunamadı.")

    predictions_dir = Path(out_dir_override) if out_dir_override else Path(split_cfg["predictions_dir"])
    logs_dir = Path(split_cfg["logs_dir"])
    predictions_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    config_hash = compute_config_hash(
        exp_cfg,
        asdict(model_cfg),
        detector_settings,
        {"split": split, "prompt_version": prompt_version},
    )
    git_commit = get_git_commit()

    # Geometri kayıtlarını yükle / gerekirse üret
    geometries = ensure_split_geometries(
        images=images,
        oracle_path=Path(split_cfg["oracle_geometry"]),
        hough_path=Path(split_cfg["hough_geometry"]),
        corrupted_path=Path(split_cfg["corrupted_geometry"]),
        detector_config_path=detector_cfg_path,
    )

    # K1 doğrudan dedektör çıktıları (M20)
    k1_path: Path | None = None
    if not skip_k1 and not audit_only:
        k1_path = (
            predictions_dir / "k1.json"
            if out_dir_override
            else Path(split_cfg.get("k1_output", predictions_dir / "k1.json"))
        )
        k1_outputs = [build_k1_outputs(geometries["hough"][img_id]) for img_id in images]
        k1_path.parent.mkdir(parents=True, exist_ok=True)
        k1_path.write_text(json.dumps(k1_outputs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Model yükleme (yalnızca audit_only değilse)
    owns_backend = False
    backend = backend_instance
    if not audit_only and backend is None:
        backend = load_vlm(model_cfg)
        owns_backend = True

    run_audits: dict[str, Any] = {}
    new_queries_executed = 0

    try:
        for run_spec in runs:
            run_id = str(run_spec["run_id"])
            condition = str(run_spec["condition"])
            geometry_source = run_spec.get("geometry_source")

            jsonl_path = predictions_dir / f"{run_id}.jsonl"
            store = JSONLCheckpointStore(jsonl_path)
            done_keys = store.completed_keys(only_ok=retry_failed_only) if resume else set()

            expected_keys: list[RecordKey] = [
                (run_id, img_id, q) for img_id in images for q in question_list
            ]

            if not audit_only:
                assert backend is not None
                for img_id, img_path in images.items():
                    pending_qs = [q for q in question_list if (run_id, img_id, q) not in done_keys]
                    if not pending_qs:
                        continue

                    raw_img = None if condition == "K2" else load_image(img_path, mode="RGB")
                    geom_record = (
                        None if geometry_source is None else geometries[geometry_source][img_id]
                    )
                    cond_input = build_condition_input(
                        condition=condition,
                        image=raw_img,
                        geometry=geom_record,
                        mosaic_config=mosaic_config if condition == "B3" else None,
                        geometry_decimals=exp_cfg.get("geometry_decimals"),
                    )

                    for q in pending_qs:
                        outcome = run_single_inference(
                            backend,
                            image=cond_input.image,
                            condition=condition,
                            question_type=q,
                            geometry_text=cond_input.geometry_text,
                            config=model_cfg,
                            prompt_version=prompt_version,
                        )
                        now_utc = datetime.now(timezone.utc).isoformat()
                        for att in outcome.attempts:
                            record = {
                                "run_id": run_id,
                                "image_id": img_id,
                                "question_type": q,
                                "condition": condition,
                                "geometry_source": geometry_source,
                                "attempt": att.attempt,
                                "parsed_response": att.parsed_response,
                                "parse_status": att.parse_status,
                                "parse_method": att.parse_method,
                                "raw_response": att.raw_response,
                                "prompt": att.prompt,
                                "model_version": backend.model_version,
                                "prompt_version": prompt_version,
                                "latency_ms": att.latency_ms,
                                "peak_vram_mb": att.peak_vram_mb,
                                "peak_ram_mb": att.peak_ram_mb,
                                "k2_image_mode": att.k2_image_mode,
                                "config_hash": config_hash,
                                "git_commit": git_commit,
                                "error": att.error,
                                "timestamp_utc": now_utc,
                            }
                            store.append(record)
                        new_queries_executed += 1

            run_audits[run_id] = store.audit(expected_keys)
    finally:
        if owns_backend and backend is not None:
            backend.unload()

    summary = {
        "split": split,
        "n_images": len(images),
        "n_runs": len(runs),
        "questions": question_list,
        "new_queries_executed": new_queries_executed,
        "backend": model_cfg.backend if backend_instance is None else backend_instance.backend_name,
        "model_id": model_cfg.model_id,
        "model_version": model_cfg.model_version,
        "prompt_version": prompt_version,
        "config_hash": config_hash,
        "git_commit": git_commit,
        "hardware": detect_hardware(),
        "predictions_dir": str(predictions_dir),
        "k1_output": str(k1_path) if k1_path else None,
        "runs": run_audits,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    log_file = logs_dir / f"run_summary_{split}.json"
    log_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="LLaVA-LE krater deney otomasyonu (Öğrenci 3)")
    ap.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    ap.add_argument("--model-config", type=Path, default=None)
    ap.add_argument("--split", choices=("pilot", "test"), default="pilot")
    ap.add_argument("--runs", nargs="*", default=None, help="Çalıştırılacak run_id veya koşul adları")
    ap.add_argument("--questions", nargs="*", default=None, help="Soru alt kümesi (count location size morphology)")
    ap.add_argument("--limit", type=int, default=None, help="Yalnızca ilk N görüntüyü işle")
    ap.add_argument("--backend", choices=("hf_llava", "mock"), default=None)
    ap.add_argument("--model-id", type=str, default=None, help="Yerel ağırlık klasörü veya HF model kimliği")
    ap.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default=None)
    ap.add_argument("--quantization", choices=("auto", "4bit", "8bit", "none"), default=None)
    ap.add_argument("--out-dir", type=Path, default=None, help="JSONL çıktı klasörü (ör. Google Drive yolu)")
    ap.add_argument("--no-resume", action="store_true", help="Önceki checkpoint kayıtlarını atlamadan yeniden çalıştır")
    ap.add_argument("--retry-failed-only", action="store_true", help="Yalnızca önceki başarısız örnekleri yeniden dene")
    ap.add_argument("--skip-k1", action="store_true")
    ap.add_argument("--audit-only", action="store_true", help="Model yüklemeden eksik/hata denetimi yap")
    return ap


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - CLI
    args = build_arg_parser().parse_args(argv)
    summary = run_experiments(
        experiments_config_path=args.config,
        model_config_path=args.model_config,
        split=args.split,
        selected_runs=args.runs,
        questions=args.questions,
        limit=args.limit,
        backend_override=args.backend,
        model_id_override=args.model_id,
        device_override=args.device,
        quantization_override=args.quantization,
        out_dir_override=args.out_dir,
        resume=not args.no_resume,
        retry_failed_only=args.retry_failed_only,
        skip_k1=args.skip_k1,
        audit_only=args.audit_only,
    )
    print(f"Split: {summary['split']} | Görüntü: {summary['n_images']} | Yeni sorgu: {summary['new_queries_executed']}")
    for run_id, audit in summary["runs"].items():
        print(
            f"  {run_id:18s} | {audit['present_unique']:3d}/{audit['expected_unique']:3d} "
            f"| ok={audit['ok_count']} fail={audit['failed_count']} missing={audit['missing_count']}"
        )


if __name__ == "__main__":  # pragma: no cover
    main()
