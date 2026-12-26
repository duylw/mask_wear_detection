"""Evaluate trained YOLO11n on unseen test split, run FP/FN error analysis, and export visual grids."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from ultralytics import YOLO

from src.predict_new import CLASS_NAMES, draw_detections_rgb, load_image_rgb, run_inference_on_image


def _compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two (N, 4) and (M, 4) xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def _load_gt_boxes_xyxy(label_path: Path, img_w: int, img_h: int) -> list[dict[str, Any]]:
    gt_boxes: list[dict[str, Any]] = []
    if not label_path.exists():
        return gt_boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        cx, cy, bw, bh = [float(v) for v in parts[1:]]
        x1 = (cx - bw / 2.0) * img_w
        y1 = (cy - bh / 2.0) * img_h
        x2 = (cx + bw / 2.0) * img_w
        y2 = (cy + bh / 2.0) * img_h
        gt_boxes.append({"class_id": cls_id, "bbox_xyxy": [x1, y1, x2, y2]})
    return gt_boxes


def _match_predictions(
    gt_boxes: list[dict[str, Any]],
    preds: list[dict[str, Any]],
    iou_thresh: float = 0.50,
) -> dict[int, dict[str, int]]:
    """Greedy class-aware matching (predictions sorted by descending confidence)."""
    counts = {0: {"tp": 0, "fp": 0, "fn": 0}, 1: {"tp": 0, "fp": 0, "fn": 0}}
    for cls_id in (0, 1):
        gt_c = [g for g in gt_boxes if g["class_id"] == cls_id]
        pr_c = sorted([p for p in preds if p["class_id"] == cls_id], key=lambda x: x["confidence"], reverse=True)

        if not gt_c and not pr_c:
            continue
        if not gt_c:
            counts[cls_id]["fp"] += len(pr_c)
            continue
        if not pr_c:
            counts[cls_id]["fn"] += len(gt_c)
            continue

        gt_arr = np.array([g["bbox_xyxy"] for g in gt_c], dtype=np.float32)
        pr_arr = np.array([p["bbox_xyxy"] for p in pr_c], dtype=np.float32)
        iou_mat = _compute_iou_matrix(pr_arr, gt_arr)

        matched_gt: set[int] = set()
        for pi in range(len(pr_c)):
            best_gi = int(np.argmax(iou_mat[pi]))
            best_iou = float(iou_mat[pi, best_gi])
            if best_iou >= iou_thresh and best_gi not in matched_gt:
                matched_gt.add(best_gi)
                counts[cls_id]["tp"] += 1
            else:
                counts[cls_id]["fp"] += 1
        counts[cls_id]["fn"] += len(gt_c) - len(matched_gt)
    return counts


def _draw_gt_overlay_rgb(image_rgb: np.ndarray, gt_boxes: list[dict[str, Any]]) -> np.ndarray:
    """Draw ground truth boxes on RGB image using cyan (with_mask) and orange (without_mask)."""
    img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    colors = {0: (200, 180, 0), 1: (0, 140, 255)}
    for g in gt_boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in g["bbox_xyxy"]]
        c = colors.get(g["class_id"], (255, 255, 255))
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), c, 2)
        label = f"GT:{CLASS_NAMES[g['class_id']]}"
        cv2.putText(img_bgr, label, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, c, 1, cv2.LINE_AA)
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def _save_2x2_grid(items: list[tuple[str, np.ndarray]], out_path: Path, suptitle: str) -> None:
    if not items:
        return
    n = min(4, len(items))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), dpi=150)
    axes_flat = axes.ravel()
    for ax, (title, img) in zip(axes_flat, items[:n]):
        ax.imshow(img)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    for ax in axes_flat[n:]:
        ax.axis("off")
    fig.suptitle(suptitle, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_training_curves(results_csv: Path, out_path: Path) -> str | None:
    if not results_csv.exists():
        return None
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    epochs = df["epoch"] if "epoch" in df.columns else np.arange(1, len(df) + 1)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), dpi=160)
    specs = [
        (("train/box_loss", "val/box_loss"), "Box Loss (Train vs Val)", "Loss"),
        (("train/cls_loss", "val/cls_loss"), "Classification Loss (Train vs Val)", "Loss"),
        (("train/dfl_loss", "val/dfl_loss"), "DFL Loss (Train vs Val)", "Loss"),
        (("metrics/precision(B)", "metrics/recall(B)"), "Precision & Recall (Val)", "Score"),
        (("metrics/mAP50(B)",), "mAP@0.5 (Val)", "mAP@0.5"),
        (("metrics/mAP50-95(B)",), "mAP@0.5:0.95 (Val)", "mAP@0.5:0.95"),
    ]
    for ax, (cols, title, ylabel) in zip(axes.ravel(), specs):
        for col in cols:
            if col in df.columns:
                label = col.replace("metrics/", "").replace("(B)", "")
                ax.plot(epochs, df[col], linewidth=1.8, label=label)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    fig.suptitle("Diễn biến huấn luyện YOLO11n trên tập Train / Val", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def _plot_confusion_matrix(cm_matrix: np.ndarray, out_path: Path) -> str:
    labels = ["with_mask", "without_mask", "background"]
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=160)
    sns.heatmap(
        cm_matrix.astype(int),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        ax=ax,
    )
    ax.set_xlabel("Nhãn thực tế (True)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Nhãn dự đoán (Predicted)", fontsize=10, fontweight="bold")
    ax.set_title("Ma trận nhầm lẫn trên tập Test (125 ảnh)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def _plot_pr_and_f1_curves(metrics: Any, pr_out: Path, f1_out: Path) -> tuple[str | None, str | None]:
    curves = getattr(metrics.box, "curves_results", None)
    if not curves or len(curves) < 2:
        return None, None

    # curves[0]: Precision-Recall curve (x=Recall, y=Precision per class)
    pr_x, pr_y = curves[0][0], curves[0][1]
    fig, ax = plt.subplots(figsize=(6.5, 5.0), dpi=160)
    colors = ["#2e8b57", "#d9534f"]
    for idx, cls_name in CLASS_NAMES.items():
        if idx < len(pr_y):
            ap50 = float(metrics.box.class_result(idx)[2])
            ax.plot(pr_x, pr_y[idx], linewidth=2.0, color=colors[idx], label=f"{cls_name} (AP@0.5={ap50:.3f})")
    mean_pr = np.mean(pr_y, axis=0)
    ax.plot(pr_x, mean_pr, linewidth=2.4, color="#1f4e79", linestyle="--", label=f"All classes (mAP@0.5={float(metrics.box.map50):.3f})")
    ax.set_xlabel("Recall", fontsize=10)
    ax.set_ylabel("Precision", fontsize=10)
    ax.set_title("Đường cong Precision-Recall (tập Test)", fontsize=11, fontweight="bold")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(pr_out, bbox_inches="tight")
    plt.close(fig)

    # curves[1]: F1-Confidence curve (x=Confidence, y=F1 per class)
    f1_x, f1_y = curves[1][0], curves[1][1]
    fig, ax = plt.subplots(figsize=(6.5, 5.0), dpi=160)
    for idx, cls_name in CLASS_NAMES.items():
        if idx < len(f1_y):
            ax.plot(f1_x, f1_y[idx], linewidth=2.0, color=colors[idx], label=cls_name)
    mean_f1 = np.mean(f1_y, axis=0)
    best_i = int(np.argmax(mean_f1))
    ax.plot(
        f1_x,
        mean_f1,
        linewidth=2.4,
        color="#1f4e79",
        linestyle="--",
        label=f"All classes (max F1={mean_f1[best_i]:.3f} @ conf={f1_x[best_i]:.2f})",
    )
    ax.set_xlabel("Confidence Threshold", fontsize=10)
    ax.set_ylabel("F1-Score", fontsize=10)
    ax.set_title("Đường cong F1-Confidence (tập Test)", fontsize=11, fontweight="bold")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(f1_out, bbox_inches="tight")
    plt.close(fig)
    return str(pr_out), str(f1_out)


def evaluate_model(
    weights: Path = Path("runs/detect/mask_yolo11n/weights/best.pt"),
    data_yaml: Path = Path("dataset_yolo/data.yaml"),
    test_images_dir: Path = Path("dataset_yolo/images/test"),
    test_labels_dir: Path = Path("dataset_yolo/labels/test"),
    eval_dir: Path = Path("artifacts/eval"),
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.50,
) -> dict[str, Any]:
    """Evaluate YOLO11n on unseen test split and produce error analysis + visual grids."""
    if not weights.exists():
        raise FileNotFoundError(f"Model weights not found: {weights}")
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    eval_dir.mkdir(parents=True, exist_ok=True)
    device: int | str = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights))

    val_run_dir = Path("runs/detect/mask_yolo11n_test")
    metrics = model.val(
        data=str(data_yaml.resolve()),
        split="test",
        imgsz=640,
        batch=8,
        device=device,
        workers=2,
        project=str(Path("runs/detect").resolve()),
        name="mask_yolo11n_test",
        exist_ok=True,
        plots=True,
    )

    overall_p = float(metrics.box.mp)
    overall_r = float(metrics.box.mr)
    overall_f1 = (2 * overall_p * overall_r / (overall_p + overall_r)) if (overall_p + overall_r) > 0 else 0.0
    overall_map50 = float(metrics.box.map50)
    overall_map50_95 = float(metrics.box.map)

    per_class: dict[str, dict[str, float]] = {}
    for cls_id, cls_name in CLASS_NAMES.items():
        p_c, r_c, ap50_c, ap_c = metrics.box.class_result(cls_id)
        f1_c = (2 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
        per_class[cls_name] = {
            "precision": round(float(p_c), 4),
            "recall": round(float(r_c), 4),
            "f1": round(float(f1_c), 4),
            "map50": round(float(ap50_c), 4),
            "map50_95": round(float(ap_c), 4),
        }

    speed = metrics.speed or {}
    infer_ms = float(speed.get("inference", 0.0))
    total_ms = float(speed.get("preprocess", 0.0)) + infer_ms + float(speed.get("postprocess", 0.0))
    fps = round(1000.0 / total_ms, 1) if total_ms > 0 else 0.0

    train_curves_path = _plot_training_curves(
        Path("runs/detect/mask_yolo11n/results.csv"), eval_dir / "training_curves.png"
    )
    cm_path = _plot_confusion_matrix(metrics.confusion_matrix.matrix, eval_dir / "confusion_matrix.png")
    pr_path, f1_path = _plot_pr_and_f1_curves(metrics, eval_dir / "pr_curve.png", eval_dir / "f1_curve.png")

    # Detailed per-image FP/FN error analysis
    test_imgs = sorted(test_images_dir.glob("*.png"))
    totals = {0: {"tp": 0, "fp": 0, "fn": 0}, 1: {"tp": 0, "fp": 0, "fn": 0}}
    image_evals: list[dict[str, Any]] = []
    latencies: list[float] = []

    for img_path in test_imgs:
        img_rgb = load_image_rgb(img_path)
        h, w = img_rgb.shape[:2]
        gt_boxes = _load_gt_boxes_xyxy(test_labels_dir / f"{img_path.stem}.txt", w, h)
        annotated_rgb, preds, lat_ms = run_inference_on_image(model, img_rgb, conf=conf_thresh, iou=0.45)
        latencies.append(lat_ms)

        m = _match_predictions(gt_boxes, preds, iou_thresh=iou_thresh)
        for cls_id in (0, 1):
            for k in ("tp", "fp", "fn"):
                totals[cls_id][k] += m[cls_id][k]

        total_err = m[0]["fp"] + m[0]["fn"] + m[1]["fp"] + m[1]["fn"]
        total_tp = m[0]["tp"] + m[1]["tp"]
        image_evals.append(
            {
                "filename": img_path.name,
                "path": img_path,
                "num_gt": len(gt_boxes),
                "num_pred": len(preds),
                "tp": total_tp,
                "fp": m[0]["fp"] + m[1]["fp"],
                "fn": m[0]["fn"] + m[1]["fn"],
                "errors": total_err,
                "has_without_mask_gt": any(g["class_id"] == 1 for g in gt_boxes),
                "annotated_rgb": annotated_rgb,
                "gt_boxes": gt_boxes,
                "img_rgb": img_rgb,
            }
        )

    # Select visual grids
    success_pool = sorted(
        [e for e in image_evals if e["errors"] == 0 and 2 <= e["num_gt"] <= 8],
        key=lambda e: (e["has_without_mask_gt"], e["num_gt"]),
        reverse=True,
    )
    if len(success_pool) < 4:
        success_pool = sorted(image_evals, key=lambda e: (e["errors"], -e["tp"]))

    crowded_pool = sorted(
        [e for e in image_evals if e["num_gt"] >= 5],
        key=lambda e: (e["num_gt"], -e["errors"]),
        reverse=True,
    )

    error_pool = sorted(
        [e for e in image_evals if e["errors"] > 0],
        key=lambda e: (e["errors"], e["fn"], e["fp"]),
        reverse=True,
    )

    _save_2x2_grid(
        [
            (f"{e['filename']} (GT={e['num_gt']}, TP={e['tp']}, FP={e['fp']}, FN={e['fn']})", e["annotated_rgb"])
            for e in success_pool[:4]
        ],
        eval_dir / "grid_success.png",
        "Minh họa dự đoán chính xác trên tập Test (xanh: with_mask, đỏ: without_mask)",
    )

    _save_2x2_grid(
        [
            (f"{e['filename']} (GT={e['num_gt']}, Pred={e['num_pred']}, TP={e['tp']}, FN={e['fn']})", e["annotated_rgb"])
            for e in crowded_pool[:4]
        ],
        eval_dir / "grid_crowded.png",
        "Minh họa dự đoán trên ảnh đông người / nhiều khuôn mặt nhỏ (tập Test)",
    )

    error_vis_items: list[tuple[str, np.ndarray]] = []
    for e in error_pool[:4]:
        # Side-by-side GT (left) vs Pred (right) inside each subplot
        gt_img = _draw_gt_overlay_rgb(e["img_rgb"], e["gt_boxes"])
        pr_img = e["annotated_rgb"]
        sep = np.full((gt_img.shape[0], 6, 3), 255, dtype=np.uint8)
        combined = np.concatenate([gt_img, sep, pr_img], axis=1)
        error_vis_items.append(
            (f"{e['filename']} | Trái: GT ({e['num_gt']}) - Phải: Pred ({e['num_pred']}) | FP={e['fp']}, FN={e['fn']}", combined)
        )
    _save_2x2_grid(
        error_vis_items,
        eval_dir / "grid_errors.png",
        "Phân tích các ca dự đoán lỗi điển hình trên tập Test (Trái: Ground Truth, Phải: Dự đoán)",
    )

    test_metrics = {
        "weights_path": str(weights),
        "num_test_images": len(test_imgs),
        "overall": {
            "precision": round(overall_p, 4),
            "recall": round(overall_r, 4),
            "f1": round(overall_f1, 4),
            "map50": round(overall_map50, 4),
            "map50_95": round(overall_map50_95, 4),
        },
        "per_class": per_class,
        "speed": {
            "val_preprocess_ms": round(float(speed.get("preprocess", 0.0)), 2),
            "val_inference_ms": round(infer_ms, 2),
            "val_postprocess_ms": round(float(speed.get("postprocess", 0.0)), 2),
            "val_total_ms": round(total_ms, 2),
            "fps": fps,
            "single_image_avg_ms": round(float(np.mean(latencies)) if latencies else 0.0, 2),
        },
        "plots": {
            "training_curves": train_curves_path,
            "confusion_matrix": cm_path,
            "pr_curve": pr_path,
            "f1_curve": f1_path,
        },
    }
    (eval_dir / "test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    error_analysis = {
        "conf_threshold": conf_thresh,
        "iou_threshold": iou_thresh,
        "per_class_counts": {
            "with_mask": totals[0],
            "without_mask": totals[1],
        },
        "total_counts": {
            "tp": totals[0]["tp"] + totals[1]["tp"],
            "fp": totals[0]["fp"] + totals[1]["fp"],
            "fn": totals[0]["fn"] + totals[1]["fn"],
        },
        "zero_error_images": sum(1 for e in image_evals if e["errors"] == 0),
        "images_with_errors": sum(1 for e in image_evals if e["errors"] > 0),
        "top_error_images": [
            {
                "filename": e["filename"],
                "num_gt": e["num_gt"],
                "num_pred": e["num_pred"],
                "tp": e["tp"],
                "fp": e["fp"],
                "fn": e["fn"],
            }
            for e in error_pool[:10]
        ],
        "grids": {
            "success": str(eval_dir / "grid_success.png"),
            "crowded": str(eval_dir / "grid_crowded.png"),
            "errors": str(eval_dir / "grid_errors.png"),
        },
    }
    (eval_dir / "error_analysis.json").write_text(
        json.dumps(error_analysis, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {"test_metrics": test_metrics, "error_analysis": error_analysis}


if __name__ == "__main__":
    out = evaluate_model()
    print(json.dumps(out["test_metrics"], indent=2, ensure_ascii=False))
    print(json.dumps(out["error_analysis"]["per_class_counts"], indent=2, ensure_ascii=False))
