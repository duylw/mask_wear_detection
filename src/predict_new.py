"""Shared inference/rendering helpers and CLI for predicting on new images."""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path
from typing import Any, BinaryIO

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO

CLASS_NAMES: dict[int, str] = {
    0: "with_mask",
    1: "without_mask",
}
# BGR colors for OpenCV drawing (green for with_mask, red for without_mask)
CLASS_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    0: (40, 180, 60),
    1: (40, 40, 220),
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_image_rgb(path_or_bytes: Path | str | bytes | BinaryIO) -> np.ndarray:
    """Safely load an image (file path, bytes, or file-like) as HxWx3 uint8 RGB."""
    if isinstance(path_or_bytes, (Path, str)):
        im = Image.open(path_or_bytes)
    elif isinstance(path_or_bytes, (bytes, bytearray)):
        im = Image.open(io.BytesIO(path_or_bytes))
    else:
        im = Image.open(path_or_bytes)

    with im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.array(im, dtype=np.uint8)


def draw_detections_rgb(
    image_rgb: np.ndarray,
    detections: list[dict[str, Any]],
) -> np.ndarray:
    """Draw bounding boxes and confidence labels on an RGB image."""
    img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]
    thickness = max(2, int(round(min(h, w) / 250)))
    font_scale = max(0.45, min(0.85, min(h, w) / 700.0))

    for det in detections:
        cls_id = int(det["class_id"])
        cls_name = str(det["class_name"])
        conf = float(det["confidence"])
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        color = CLASS_COLORS_BGR.get(cls_id, (255, 180, 0))
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, thickness)

        label = f"{cls_name} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1))
        ty = y1 - 6 if y1 - th - 8 >= 0 else y2 + th + 6
        box_y1 = max(0, ty - th - 4)
        box_y2 = min(h - 1, ty + baseline + 2)
        box_x2 = min(w - 1, x1 + tw + 6)
        cv2.rectangle(img_bgr, (x1, box_y1), (box_x2, box_y2), color, -1)
        cv2.putText(
            img_bgr,
            label,
            (x1 + 3, max(th + 2, ty)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def run_inference_on_image(
    model: YOLO,
    image_rgb: np.ndarray,
    conf: float = 0.25,
    iou: float = 0.45,
) -> tuple[np.ndarray, list[dict[str, Any]], float]:
    """Run YOLO inference on an RGB numpy array and return annotated RGB, detections, latency_ms."""
    if image_rgb.ndim == 2:
        image_rgb = np.stack([image_rgb] * 3, axis=-1)
    elif image_rgb.ndim == 3 and image_rgb.shape[2] == 4:
        image_rgb = image_rgb[:, :, :3]
    image_rgb = np.ascontiguousarray(image_rgb, dtype=np.uint8)

    img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    t0 = time.perf_counter()
    results = model.predict(source=img_bgr, conf=conf, iou=iou, verbose=False)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    detections: list[dict[str, Any]] = []
    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
        boxes = results[0].boxes
        xyxy_arr = boxes.xyxy.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)
        conf_arr = boxes.conf.cpu().numpy()

        for xyxy, cls_id, score in zip(xyxy_arr, cls_arr, conf_arr):
            detections.append(
                {
                    "class_id": int(cls_id),
                    "class_name": CLASS_NAMES.get(int(cls_id), str(cls_id)),
                    "confidence": round(float(score), 4),
                    "bbox_xyxy": [round(float(v), 1) for v in xyxy.tolist()],
                }
            )

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    annotated_rgb = draw_detections_rgb(image_rgb, detections)
    return annotated_rgb, detections, latency_ms


def _select_showcase_images(test_dir: Path, count: int = 6) -> list[Path]:
    """Select diverse unseen test images by reading their label counts."""
    lbl_dir = test_dir.parent.parent / "labels" / "test"
    candidates: list[tuple[int, int, Path]] = []
    for img_path in sorted(test_dir.glob("*")):
        if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        n_total = 0
        n_without = 0
        if lbl_path.exists():
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            n_total = len(lines)
            n_without = sum(1 for ln in lines if ln.startswith("1 "))
        candidates.append((n_total, n_without, img_path))

    if len(candidates) <= count:
        return [c[2] for c in candidates]

    # Pick a mix: single/few faces, mixed classes, and crowded scenes
    selected: list[Path] = []
    mixed = [c for c in candidates if c[1] > 0 and 2 <= c[0] <= 8]
    small_clean = [c for c in candidates if c[1] == 0 and 1 <= c[0] <= 3]
    crowded = sorted([c for c in candidates if c[0] >= 6], key=lambda x: x[0], reverse=True)

    for bucket, quota in ((mixed, 2), (small_clean, 2), (crowded, 2)):
        for item in bucket:
            if len(selected) >= count:
                break
            if item[2] not in selected:
                selected.append(item[2])
                quota -= 1
                if quota <= 0:
                    break

    for item in candidates:
        if len(selected) >= count:
            break
        if item[2] not in selected:
            selected.append(item[2])

    return selected[:count]


def _save_collage(items: list[tuple[str, np.ndarray, int, int]], out_path: Path) -> None:
    if not items:
        return
    n = min(6, len(items))
    cols = 3 if n >= 3 else n
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.2 * rows), dpi=150)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (fname, img_rgb, n_with, n_without) in zip(axes_flat, items[:n]):
        ax.imshow(img_rgb)
        ax.set_title(f"{fname}\nwith_mask: {n_with} | without_mask: {n_without}", fontsize=9)
        ax.axis("off")

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def predict_folder(
    weights: Path = Path("runs/detect/mask_yolo11n/weights/best.pt"),
    source: Path = Path("test_new_images"),
    fallback_test_dir: Path = Path("dataset_yolo/images/test"),
    out_dir: Path = Path("artifacts/new_images"),
    conf: float = 0.25,
    iou: float = 0.45,
) -> dict[str, Any]:
    """Run inference on all images in `source` (or unseen test showcase fallback)."""
    if not weights.exists():
        raise FileNotFoundError(f"Model weights not found: {weights}")

    image_paths: list[Path] = []
    source_mode = "user_new_images"
    if source.is_file() and source.suffix.lower() in IMAGE_EXTENSIONS:
        image_paths = [source]
    elif source.is_dir():
        image_paths = sorted(
            p for p in source.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

    if not image_paths:
        source_mode = "unseen_test_showcase"
        image_paths = _select_showcase_images(fallback_test_dir, count=6)

    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))

    records: list[dict[str, Any]] = []
    collage_items: list[tuple[str, np.ndarray, int, int]] = []

    for img_path in image_paths:
        img_rgb = load_image_rgb(img_path)
        annotated_rgb, detections, latency_ms = run_inference_on_image(model, img_rgb, conf=conf, iou=iou)
        n_with = sum(1 for d in detections if d["class_id"] == 0)
        n_without = sum(1 for d in detections if d["class_id"] == 1)

        out_img_path = out_dir / f"pred_{img_path.stem}.png"
        Image.fromarray(annotated_rgb).save(out_img_path)

        records.append(
            {
                "filename": img_path.name,
                "output_path": str(out_img_path),
                "total_faces": len(detections),
                "with_mask": n_with,
                "without_mask": n_without,
                "latency_ms": latency_ms,
                "detections": detections,
            }
        )
        collage_items.append((img_path.name, annotated_rgb, n_with, n_without))

    grid_path = out_dir / "grid_new_images.png"
    _save_collage(collage_items, grid_path)

    summary = {
        "source_mode": source_mode,
        "source_path": str(source),
        "weights_path": str(weights),
        "conf_threshold": conf,
        "iou_threshold": iou,
        "num_images": len(records),
        "total_detections": sum(r["total_faces"] for r in records),
        "total_with_mask": sum(r["with_mask"] for r in records),
        "total_without_mask": sum(r["without_mask"] for r in records),
        "avg_latency_ms": round(
            float(np.mean([r["latency_ms"] for r in records])) if records else 0.0, 2
        ),
        "grid_path": str(grid_path),
        "images": records,
    }
    (out_dir / "predictions_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLO11n mask detection on new images.")
    parser.add_argument("--weights", type=Path, default=Path("runs/detect/mask_yolo11n/weights/best.pt"))
    parser.add_argument("--source", type=Path, default=Path("test_new_images"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/new_images"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    args = parser.parse_args()

    summary = predict_folder(
        weights=args.weights,
        source=args.source,
        out_dir=args.out_dir,
        conf=args.conf,
        iou=args.iou,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "images"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
