# Face Mask Object Detection Lab (YOLO11n + Streamlit)

- **Môn học:** Xử lý ảnh
- **Lớp:** CS406.R11
- **Sinh viên:** Lương Quang Duy — **MSSV:** 23520368

Hệ thống phát hiện tình trạng đeo khẩu trang 2 lớp thuần túy (`with_mask`, `without_mask`) sử dụng **YOLO11n (Ultralytics)** trên GPU cục bộ (GTX 1650 4GB), quản lý môi trường bằng **`uv`**, kèm ứng dụng prototype **Streamlit** và script tự động tổng hợp báo cáo Word (`.docx`).

## Cấu trúc thư mục

```text
object_detection/
├── data/                              # Dữ liệu gốc Pascal VOC (853 ảnh, chỉ đọc)
├── dataset_yolo/                      # Dữ liệu đã lọc 2 lớp (832 ảnh) & chia 70/15/15
├── src/
│   ├── prepare_dataset.py             # Lọc 2 lớp, chia stratified 70/15/15, vẽ biểu đồ EDA
│   ├── train.py                       # Huấn luyện YOLO11n trên GPU
│   ├── evaluate.py                    # Đánh giá tập Test, phân tích lỗi FP/FN, xuất lưới ảnh
│   ├── predict_new.py                 # Dự đoán trên ảnh mới + helper dùng chung cho Streamlit
│   └── generate_report.py             # Tổng hợp báo cáo Word 5-10 trang từ artifact thật
├── tests/
│   └── test_prepare_dataset.py        # Unit test cho bước làm sạch & chia dữ liệu
├── test_new_images/                   # Bỏ ảnh mới ngoài dataset vào đây để thử nghiệm
├── artifacts/                         # Kết quả EDA, metrics JSON, phân tích lỗi & lưới ảnh
├── runs/                              # Checkpoint & log huấn luyện của Ultralytics
├── report/
│   └── BaoCao_Lab_MaskDetection.docx  # Báo cáo Word hoàn chỉnh (8 mục)
├── app.py                             # Ứng dụng web prototype Streamlit
└── pyproject.toml                     # Cấu hình môi trường & thư viện cho uv
```

## Hướng dẫn chạy lại toàn bộ quy trình

### 1. Cài đặt môi trường (`uv`, Python 3.12 + PyTorch CUDA)
```powershell
uv sync
```

### 2. Chạy unit test & chuẩn bị dữ liệu YOLO + EDA
```powershell
uv run pytest tests/test_prepare_dataset.py -v
uv run python src/prepare_dataset.py
```

### 3. Huấn luyện mô hình YOLO11n trên GPU
```powershell
uv run python src/train.py
```

### 4. Đánh giá trên tập Test & thử nghiệm trên ảnh mới
```powershell
uv run python src/evaluate.py
uv run python src/predict_new.py --source test_new_images
```

### 5. Xuất báo cáo Word (`.docx`)
```powershell
uv run python src/generate_report.py
```

### 6. Chạy ứng dụng Prototype Streamlit
```powershell
uv run streamlit run app.py
```
