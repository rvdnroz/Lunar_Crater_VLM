"""Qwen3-VL ile deney matrisini yürütür (ek deney). Runner mantığı aynıdır, yalnız model değişir."""

import argparse
from pathlib import Path

from experiments.experiment_runner import run_experiments
from src.vlm.model_loader import load_model_config
from src.vlm.qwen_backend import QwenVLBackend

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=("pilot", "test"), required=True)
ap.add_argument("--limit", type=int)
ap.add_argument("--runs", nargs="*")
ap.add_argument("--out-dir", type=Path)
ap.add_argument("--retry-failed-only", action="store_true")
a = ap.parse_args()

config = Path("configs/experiments_qwen.yaml")
summary = run_experiments(
    experiments_config_path=config, split=a.split, limit=a.limit, selected_runs=a.runs,
    out_dir_override=a.out_dir, retry_failed_only=a.retry_failed_only,
    backend_instance=QwenVLBackend(load_model_config("configs/model_qwen.yaml")),
)
for run_id, au in summary["runs"].items():
    print(f"  {run_id:20s} | {au['present_unique']}/{au['expected_unique']} "
          f"| ok={au['ok_count']} fail={au['failed_count']} missing={au['missing_count']}")
