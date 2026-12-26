"""Streamlit prototype for 2-class Face Mask Object Detection (YOLO11n)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
from ultralytics import YOLO

from src.predict_new import load_image_rgb, run_inference_on_image

WEIGHTS_PATH = Path("runs/detect/mask_yolo11n/weights/best.pt")
SAMPLE_DIR = Path("dataset_yolo/images/test")

st.set_page_config(
    page_title="Phát Hiện Đeo Khẩu Trang (YOLO11n)",
    page_icon="😷",
    layout="wide",
)


@st.cache_resource
def load_detector(weights_path: str) -> YOLO:
    return YOLO(weights_path)


def get_sample_images(limit: int = 8) -> list[Path]:
    if not SAMPLE_DIR.exists():
        return []
    return sorted(SAMPLE_DIR.glob("*.png"))[:limit]


def main() -> None:
    st.title("😷 Ứng Dụng Phát Hiện Tình Trạng Đeo Khẩu Trang (YOLO11n)")
    st.caption("Phân loại 2 lớp: `with_mask` (màu xanh lá) và `without_mask` (màu đỏ).")

    if not WEIGHTS_PATH.exists():
        st.error(
            f"Không tìm thấy file trọng số mô hình tại `{WEIGHTS_PATH}`.\n\n"
            "Vui lòng chạy lệnh `uv run python src/train.py` để huấn luyện mô hình trước khi mở ứng dụng."
        )
        st.stop()

    model = load_detector(str(WEIGHTS_PATH))

    with st.sidebar:
        st.header("⚙️ Cấu hình dò tìm")
        conf_thresh = st.slider(
            "Ngưỡng tin cậy (Confidence)",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
        )
        iou_thresh = st.slider(
            "Ngưỡng NMS IoU",
            min_value=0.10,
            max_value=0.95,
            value=0.45,
            step=0.05,
        )
        st.divider()
        input_mode = st.radio(
            "Nguồn ảnh đầu vào",
            options=["Tải ảnh lên", "Chọn ảnh mẫu (tập Test)"],
        )

    image_rgb = None
    image_label = ""

    if input_mode == "Tải ảnh lên":
        uploaded = st.file_uploader(
            "Chọn ảnh cần kiểm tra (.jpg, .jpeg, .png, .webp)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is not None:
            image_rgb = load_image_rgb(uploaded.getvalue())
            image_label = uploaded.name
    else:
        samples = get_sample_images(limit=8)
        if not samples:
            st.warning("Chưa có ảnh mẫu trong `dataset_yolo/images/test/`. Hãy chạy `prepare_dataset.py` trước.")
        else:
            selected_name = st.selectbox("Chọn ảnh mẫu", [p.name for p in samples])
            selected_path = SAMPLE_DIR / selected_name
            image_rgb = load_image_rgb(selected_path)
            image_label = selected_name

    if image_rgb is None:
        st.info("Hãy tải một ảnh lên hoặc chọn ảnh mẫu ở thanh bên trái để bắt đầu dò tìm.")
        return

    annotated_rgb, detections, latency_ms = run_inference_on_image(
        model=model,
        image_rgb=image_rgb,
        conf=conf_thresh,
        iou=iou_thresh,
    )

    n_total = len(detections)
    n_with = sum(1 for d in detections if d["class_id"] == 0)
    n_without = sum(1 for d in detections if d["class_id"] == 1)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tổng khuôn mặt", n_total)
    m2.metric("Đeo khẩu trang (with_mask)", n_with)
    m3.metric("Không đeo (without_mask)", n_without)
    m4.metric("Thời gian xử lý", f"{latency_ms:.1f} ms")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Ảnh gốc")
        st.image(image_rgb, caption=image_label, use_container_width=True)
    with col_right:
        st.subheader("Kết quả dò tìm")
        st.image(annotated_rgb, caption=f"Phát hiện {n_total} đối tượng", use_container_width=True)

    st.subheader("Chi tiết từng đối tượng phát hiện")
    if detections:
        rows = [
            {
                "STT": idx,
                "Lớp": d["class_name"],
                "Độ tin cậy": f"{d['confidence']:.2%}",
                "Bounding Box [x1, y1, x2, y2]": str(d["bbox_xyxy"]),
            }
            for idx, d in enumerate(detections, start=1)
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("Không phát hiện khuôn mặt nào với ngưỡng tin cậy hiện tại. Bạn có thể giảm Confidence threshold để thử lại.")


if __name__ == "__main__":
    main()
