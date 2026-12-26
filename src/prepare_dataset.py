"""Clean Pascal VOC face mask dataset into 2 pure YOLO classes and generate EDA charts."""

from __future__ import annotations

import json
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image
from sklearn.model_selection import train_test_split

CLASS_MAP: dict[str, int] = {
    "with_mask": 0,
    "without_mask": 1,
}
INV_CLASS_MAP: dict[int, str] = {v: k for k, v in CLASS_MAP.items()}


def parse_voc_xml(
    xml_path: Path,
    img_width: int,
    img_height: int,
) -> tuple[list[tuple[int, float, float, float, float]], dict[str, int]]:
    """Parse a Pascal VOC XML annotation into normalized YOLO boxes for valid 2 classes.

    Coordinates are clamped to [0, img_width] and [0, img_height]. Degenerate boxes
    (width <= 0 or height <= 0) and classes outside CLASS_MAP are excluded from the
    returned box list while still counted in raw_counts.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    boxes: list[tuple[int, float, float, float, float]] = []
    raw_counts: Counter[str] = Counter()

    for obj in root.findall("object"):
        name_el = obj.find("name")
        bbox_el = obj.find("bndbox")
        if name_el is None or bbox_el is None or name_el.text is None:
            continue
        cls_name = name_el.text.strip()
        raw_counts[cls_name] += 1

        if cls_name not in CLASS_MAP:
            continue

        xmin = float(bbox_el.findtext("xmin", "0"))
        ymin = float(bbox_el.findtext("ymin", "0"))
        xmax = float(bbox_el.findtext("xmax", "0"))
        ymax = float(bbox_el.findtext("ymax", "0"))

        xmin = max(0.0, min(xmin, float(img_width)))
        xmax = max(0.0, min(xmax, float(img_width)))
        ymin = max(0.0, min(ymin, float(img_height)))
        ymax = max(0.0, min(ymax, float(img_height)))

        bw = xmax - xmin
        bh = ymax - ymin
        if bw <= 0.0 or bh <= 0.0:
            continue

        cx = (xmin + xmax) / 2.0 / float(img_width)
        cy = (ymin + ymax) / 2.0 / float(img_height)
        wn = bw / float(img_width)
        hn = bh / float(img_height)

        boxes.append((CLASS_MAP[cls_name], cx, cy, wn, hn))

    return boxes, dict(raw_counts)


def stratified_split_records(
    records: list[dict[str, Any]],
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict[str, list[dict[str, Any]]]:
    """Stratified train/val/test split based on `has_without_mask`."""
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("Invalid split ratios")

    stratify_labels = [int(bool(r["has_without_mask"])) for r in records]
    n_total = len(records)
    n_train = round(n_total * train_ratio)
    n_val = round(n_total * val_ratio)
    n_test = n_total - n_train - n_val

    train_recs, temp_recs = train_test_split(
        records,
        train_size=n_train,
        test_size=n_val + n_test,
        random_state=seed,
        stratify=stratify_labels,
    )

    temp_labels = [int(bool(r["has_without_mask"])) for r in temp_recs]
    val_recs, test_recs = train_test_split(
        temp_recs,
        train_size=n_val,
        test_size=n_test,
        random_state=seed,
        stratify=temp_labels,
    )

    return {
        "train": list(train_recs),
        "val": list(val_recs),
        "test": list(test_recs),
    }


def _plot_class_distribution(
    raw_counts: dict[str, int],
    clean_counts: dict[str, int],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=160)

    raw_labels = ["with_mask", "without_mask", "mask_weared_incorrect"]
    raw_vals = [raw_counts.get(k, 0) for k in raw_labels]
    raw_colors = ["#2e8b57", "#d9534f", "#f0ad4e"]
    bars0 = axes[0].bar(raw_labels, raw_vals, color=raw_colors, edgecolor="black", alpha=0.88)
    axes[0].set_title("Phân bố nhãn gốc (853 ảnh, 3 lớp)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Số lượng Bounding Box")
    axes[0].tick_params(axis="x", rotation=12)
    for b in bars0:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 35, f"{int(b.get_height())}", ha="center", fontsize=9)

    clean_labels = ["with_mask", "without_mask"]
    clean_vals = [clean_counts.get(k, 0) for k in clean_labels]
    clean_colors = ["#2e8b57", "#d9534f"]
    bars1 = axes[1].bar(clean_labels, clean_vals, color=clean_colors, edgecolor="black", alpha=0.88)
    axes[1].set_title("Sau khi lọc 2 lớp thuần túy (832 ảnh)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Số lượng Bounding Box")
    for b in bars1:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 35, f"{int(b.get_height())}", ha="center", fontsize=9)

    for ax in axes:
        ax.set_ylim(0, max(raw_vals) * 1.15)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_split_distribution(splits_summary: dict[str, dict[str, Any]], out_path: Path) -> None:
    split_names = ["train", "val", "test"]
    x = np.arange(len(split_names))
    width = 0.35

    with_vals = [splits_summary[s]["boxes"]["with_mask"] for s in split_names]
    without_vals = [splits_summary[s]["boxes"]["without_mask"] for s in split_names]
    img_vals = [splits_summary[s]["images"] for s in split_names]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=160)

    bars_img = axes[0].bar(split_names, img_vals, color=["#4c72b0", "#55a868", "#c44e52"], edgecolor="black", alpha=0.88)
    axes[0].set_title("Số lượng ảnh theo từng tập (70/15/15)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Số lượng ảnh")
    axes[0].set_ylim(0, max(img_vals) * 1.18)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars_img:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 8, f"{int(b.get_height())}", ha="center", fontsize=9)

    b1 = axes[1].bar(x - width / 2, with_vals, width, label="with_mask", color="#2e8b57", edgecolor="black", alpha=0.88)
    b2 = axes[1].bar(x + width / 2, without_vals, width, label="without_mask", color="#d9534f", edgecolor="black", alpha=0.88)
    axes[1].set_title("Phân bố Bounding Box trên Train / Val / Test", fontsize=11, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(split_names)
    axes[1].set_ylabel("Số lượng Bounding Box")
    axes[1].set_ylim(0, max(with_vals) * 1.18)
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for b in list(b1) + list(b2):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 25, f"{int(b.get_height())}", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_bbox_size_distribution(
    widths: list[float],
    heights: list[float],
    faces_per_image: list[int],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=160)

    axes[0].scatter(widths, heights, alpha=0.25, s=12, color="#1f77b4", edgecolors="none")
    axes[0].set_title("Phân bố kích thước tương đối Bounding Box", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Chiều rộng chuẩn hóa (w / W)")
    axes[0].set_ylabel("Chiều cao chuẩn hóa (h / H)")
    axes[0].set_xlim(0, 1.0)
    axes[0].set_ylim(0, 1.0)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    max_faces = min(max(faces_per_image), 25)
    clipped = [min(f, max_faces) for f in faces_per_image]
    axes[1].hist(clipped, bins=range(1, max_faces + 2), color="#5c8a8a", edgecolor="black", alpha=0.85, align="left")
    axes[1].set_title("Phân bố số khuôn mặt trên mỗi ảnh", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Số khuôn mặt / ảnh (gộp >=25)")
    axes[1].set_ylabel("Số lượng ảnh")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def prepare_dataset(
    data_dir: Path = Path("data"),
    out_dir: Path = Path("dataset_yolo"),
    eda_dir: Path = Path("artifacts/eda"),
    seed: int = 42,
) -> dict[str, Any]:
    """Filter raw VOC dataset to 2 pure classes, split 70/15/15, export YOLO format & EDA."""
    images_dir = data_dir / "images"
    ann_dir = data_dir / "annotations"

    xml_files = sorted(ann_dir.glob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No XML annotations found in {ann_dir}")

    raw_class_counts: Counter[str] = Counter()
    clean_class_counts: Counter[str] = Counter()
    dropped_only_incorrect = 0
    mixed_incorrect_kept = 0
    records: list[dict[str, Any]] = []

    all_w: list[float] = []
    all_h: list[float] = []
    all_areas: list[float] = []
    faces_per_image: list[int] = []

    for xml_path in xml_files:
        stem = xml_path.stem
        img_path = images_dir / f"{stem}.png"
        if not img_path.exists():
            matches = list(images_dir.glob(f"{stem}.*"))
            if not matches:
                raise FileNotFoundError(f"Missing image for annotation {xml_path.name}")
            img_path = matches[0]

        with Image.open(img_path) as im:
            img_w, img_h = im.size

        boxes, raw_counts = parse_voc_xml(xml_path, img_width=img_w, img_height=img_h)
        raw_class_counts.update(raw_counts)

        has_incorrect = raw_counts.get("mask_weared_incorrect", 0) > 0
        if not boxes:
            if has_incorrect:
                dropped_only_incorrect += 1
            continue

        if has_incorrect:
            mixed_incorrect_kept += 1

        has_without_mask = any(b[0] == CLASS_MAP["without_mask"] for b in boxes)
        for cls_id, _, _, wn, hn in boxes:
            clean_class_counts[INV_CLASS_MAP[cls_id]] += 1
            all_w.append(wn)
            all_h.append(hn)
            all_areas.append(wn * hn)
        faces_per_image.append(len(boxes))

        records.append(
            {
                "filename": img_path.name,
                "stem": stem,
                "img_path": img_path,
                "boxes": boxes,
                "has_without_mask": has_without_mask,
                "width": img_w,
                "height": img_h,
            }
        )

    splits = stratified_split_records(records, seed=seed, train_ratio=0.70, val_ratio=0.15)

    if out_dir.exists():
        shutil.rmtree(out_dir)

    splits_summary: dict[str, dict[str, Any]] = {}
    for split_name, split_recs in splits.items():
        img_out = out_dir / "images" / split_name
        lbl_out = out_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        split_box_counts: Counter[str] = Counter()
        for rec in split_recs:
            shutil.copy2(rec["img_path"], img_out / rec["filename"])
            label_lines = [
                f"{cls_id} {cx:.6f} {cy:.6f} {wn:.6f} {hn:.6f}"
                for cls_id, cx, cy, wn, hn in rec["boxes"]
            ]
            (lbl_out / f"{rec['stem']}.txt").write_text("\n".join(label_lines) + "\n", encoding="utf-8")
            for cls_id, *_ in rec["boxes"]:
                split_box_counts[INV_CLASS_MAP[cls_id]] += 1

        splits_summary[split_name] = {
            "images": len(split_recs),
            "images_with_without_mask": sum(1 for r in split_recs if r["has_without_mask"]),
            "boxes": {
                "with_mask": split_box_counts["with_mask"],
                "without_mask": split_box_counts["without_mask"],
                "total": split_box_counts["with_mask"] + split_box_counts["without_mask"],
            },
        }

    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "with_mask", 1: "without_mask"},
    }
    (out_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    eda_dir.mkdir(parents=True, exist_ok=True)
    _plot_class_distribution(dict(raw_class_counts), dict(clean_class_counts), eda_dir / "class_distribution.png")
    _plot_split_distribution(splits_summary, eda_dir / "split_distribution.png")
    _plot_bbox_size_distribution(all_w, all_h, faces_per_image, eda_dir / "bbox_size_distribution.png")

    areas_np = np.array(all_areas, dtype=float)
    stats = {
        "seed": seed,
        "raw_images": len(xml_files),
        "raw_class_counts": dict(raw_class_counts),
        "raw_total_boxes": sum(raw_class_counts.values()),
        "dropped_only_incorrect_images": dropped_only_incorrect,
        "mixed_incorrect_images_kept": mixed_incorrect_kept,
        "clean_images": len(records),
        "clean_class_counts": {
            "with_mask": clean_class_counts["with_mask"],
            "without_mask": clean_class_counts["without_mask"],
        },
        "clean_total_boxes": sum(clean_class_counts.values()),
        "imbalance_ratio_with_to_without": round(
            clean_class_counts["with_mask"] / max(1, clean_class_counts["without_mask"]), 2
        ),
        "faces_per_image": {
            "min": int(min(faces_per_image)),
            "median": float(np.median(faces_per_image)),
            "mean": round(float(np.mean(faces_per_image)), 2),
            "max": int(max(faces_per_image)),
        },
        "bbox_area_summary": {
            "median_rel_area": round(float(np.median(areas_np)), 5),
            "mean_rel_area": round(float(np.mean(areas_np)), 5),
            "small_boxes_pct_lt_1pct_area": round(float((areas_np < 0.01).mean() * 100.0), 2),
        },
        "splits": splits_summary,
    }
    (eda_dir / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return stats


if __name__ == "__main__":
    result = prepare_dataset()
    print(json.dumps(result, indent=2, ensure_ascii=False))
