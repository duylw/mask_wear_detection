"""Train YOLO11n face mask detector on local GTX 1650 GPU."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from ultralytics import YOLO


def train_model(
    data_yaml: Path = Path("dataset_yolo/data.yaml"),
    model_name: str = "yolo11n.pt",
    epochs: int = 80,
    imgsz: int = 640,
    batch: int = 8,
    patience: int = 20,
    seed: int = 42,
    project: Path = Path("runs/detect"),
    name: str = "mask_yolo11n",
    summary_path: Path = Path("artifacts/train_summary.json"),
) -> dict[str, Any]:
    """Fine-tune YOLO11n on the prepared 2-class mask dataset and export summary JSON."""
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    use_cuda = torch.cuda.is_available()
    device: int | str = 0 if use_cuda else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    if not use_cuda:
        print("WARNING: CUDA not available; falling back to CPU training.")

    model = YOLO(model_name)
    start_time = time.perf_counter()

    model.train(
        data=str(data_yaml.resolve()),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        device=device,
        amp=True,
        workers=2,
        seed=seed,
        deterministic=True,
        project=str(project.resolve()),
        name=name,
        exist_ok=True,
        plots=True,
    )

    elapsed_sec = round(time.perf_counter() - start_time, 2)
    run_dir = project / name
    weights_path = run_dir / "weights" / "best.pt"
    results_csv = run_dir / "results.csv"
    results_png = run_dir / "results.png"

    best_val_metrics: dict[str, Any] = {}
    epochs_completed = 0
    if results_csv.exists():
        df = pd.read_csv(results_csv)
        df.columns = [c.strip() for c in df.columns]
        epochs_completed = len(df)
        if epochs_completed > 0 and "metrics/mAP50(B)" in df.columns:
            best_idx = int(df["metrics/mAP50(B)"].idxmax())
            row = df.iloc[best_idx]
            best_val_metrics = {
                "best_epoch": int(row["epoch"]) if "epoch" in df.columns else best_idx + 1,
                "precision": round(float(row.get("metrics/precision(B)", 0.0)), 4),
                "recall": round(float(row.get("metrics/recall(B)", 0.0)), 4),
                "map50": round(float(row.get("metrics/mAP50(B)", 0.0)), 4),
                "map50_95": round(float(row.get("metrics/mAP50-95(B)", 0.0)), 4),
                "val_box_loss": round(float(row.get("val/box_loss", 0.0)), 4),
                "val_cls_loss": round(float(row.get("val/cls_loss", 0.0)), 4),
                "val_dfl_loss": round(float(row.get("val/dfl_loss", 0.0)), 4),
            }

    summary = {
        "model_name": model_name,
        "weights_path": str(weights_path),
        "device": f"cuda:{device}" if use_cuda else "cpu",
        "gpu_name": gpu_name,
        "imgsz": imgsz,
        "batch": batch,
        "epochs_configured": epochs,
        "epochs_completed": epochs_completed,
        "patience": patience,
        "seed": seed,
        "workers": 2,
        "amp": True,
        "train_time_sec": elapsed_sec,
        "best_val_metrics": best_val_metrics,
        "results_csv_path": str(results_csv),
        "results_png_path": str(results_png),
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO11n face mask detector.")
    parser.add_argument("--data", type=Path, default=Path("dataset_yolo/data.yaml"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = train_model(
        data_yaml=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
