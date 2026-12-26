# Thiết Kế Bài Lab: Phát Hiện Tình Trạng Đeo Khẩu Trang (Object Detection)

- **Ngày tạo:** 2026-12-26
- **Nguồn yêu cầu:** `lab_des.txt` và bộ dữ liệu `data/`
- **Quy mô công việc:** Dự án bài lab hoàn chỉnh (xử lý dữ liệu, huấn luyện & đánh giá mô hình, thử nghiệm ảnh mới & phân tích lỗi, ứng dụng prototype web, và bản nháp báo cáo 5–10 trang).

---

## 1. Mục đích & Bối cảnh (Intent & Why)

Hoàn thiện trọn bộ bài lab môn Xử lý ảnh (UIT - XLA) về bài toán **Object Detection phát hiện tình trạng đeo khẩu trang** trên ảnh tĩnh. Sản phẩm cần đảm bảo chạy thực nghiệm thật trên máy cá nhân, tạo ra kết quả định lượng và hình ảnh minh họa thuyết phục để viết báo cáo nộp môn (5–10 trang), đồng thời có ứng dụng prototype đơn giản giúp demo trực quan (đáp ứng mục Option nâng cao để tối ưu điểm).

---

## 2. Mục tiêu, Ngoài phạm vi & Anti-goals

### Mục tiêu (Goals)
1. **Xây dựng pipeline dữ liệu sạch 2 lớp thuần túy** từ `data/` (`with_mask`, `without_mask`) theo đúng yêu cầu đề bài.
2. **Huấn luyện và đánh giá mô hình YOLO11n** trực tiếp trên GPU cục bộ (GTX 1650 4GB) với môi trường `uv` (`.venv`), đạt độ chính xác tốt và xuất đầy đủ chỉ số đánh giá (mAP@0.5, mAP@0.5:0.95, Precision, Recall, F1, Confusion Matrix, PR/F1 curves, tốc độ suy luận).
3. **Thử nghiệm trên ảnh mới & phân tích kết quả**: Đánh giá trên tập test độc lập (chưa thấy khi train/val) và một bộ ảnh mới ngoài dataset (nhiều tình huống: cận cảnh, đông người, góc nghiêng, ánh sáng yếu/che khuất), kèm phân tích các ca dự đoán đúng/sai (False Positive, False Negative).
4. **Xây dựng ứng dụng Prototype (Mục 5 Option)**: Web app Streamlit đơn giản cho phép upload ảnh, chỉnh ngưỡng tin cậy (confidence threshold), hiển thị ảnh kết quả có bounding box màu sắc phân biệt 2 lớp và thống kê số lượng từng lớp.
5. **Soạn bản nháp báo cáo hoàn chỉnh (5–10 trang, định dạng `.docx`)**: Đầy đủ 8 mục bắt buộc trong `lab_des.txt`, chèn sẵn bảng số liệu thật, biểu đồ và hình minh họa dự đoán từ kết quả chạy thực nghiệm.

### Ngoài phạm vi (Non-goals)
- Không phát hiện lớp thứ 3 (`mask_weared_incorrect`).
- Không làm nhận diện real-time qua webcam/video streaming hay triển khai lên cloud/server công cộng.
- Không huấn luyện so sánh nhiều họ kiến trúc khác nhau (ví dụ Faster R-CNN vs YOLO).
- Không tự thu thập hay gán nhãn lại quy mô lớn cho dataset gốc.

### Anti-goals (Những điều khiến bài lab thất bại dù code chạy được)
- **Rò rỉ dữ liệu (Data Leakage)**: Dùng chung ảnh giữa tập train và val/test hoặc dùng ảnh đã train làm "ảnh mới" minh họa kết quả.
- **Số liệu giả / không khớp**: Số liệu hoặc biểu đồ trong báo cáo không khớp với kết quả thực tế từ model vừa huấn luyện.
- **Tràn VRAM / không tái lập được**: Cấu hình train vượt quá 4GB VRAM của GTX 1650 hoặc không có seed cố định / môi trường `uv` rõ ràng để chạy lại.
- **Báo cáo thiếu mục hoặc quá sơ sài**: Không đủ 8 mục trong `lab_des.txt` hoặc thiếu ảnh minh họa/nhận xét hạn chế cụ thể.

---

## 3. Ràng buộc (Constraints)

- **Phần cứng**: Máy Windows có GPU `NVIDIA GeForce GTX 1650 (4GB VRAM)`. Batch size, `imgsz` và số worker phải được cấu hình an toàn trong giới hạn 4GB VRAM (ví dụ `imgsz=640`, `batch=8` hoặc `batch=16` tùy mức VRAM thực tế, `amp=True`, `workers=2` hoặc `4` phù hợp Windows).
- **Môi trường Python**: Sử dụng `uv` (hiện cài sẵn `uv 0.9.9`) tạo môi trường ảo `.venv` riêng trong thư mục dự án. Do Python hệ thống là 3.13.5, ưu tiên dùng **Python 3.12** qua `uv` *(quyết định đề xuất của người thiết kế)* để đảm bảo tương thích wheel ổn định với PyTorch CUDA, `ultralytics`, `opencv-python`, `streamlit`, `python-docx`.
- **Dữ liệu gốc (`data/`)**:
  - Gồm 853 ảnh `.png` trong `data/images/` và 853 file nhãn Pascal VOC `.xml` trong `data/annotations/`.
  - Phân bố nhãn gốc: `with_mask`: 3.232, `without_mask`: 717, `mask_weared_incorrect`: 123 (tổng 4.072 box).
  - Có 97 ảnh chứa `mask_weared_incorrect`, trong đó 21 ảnh chỉ có duy nhất lớp này; 76 ảnh còn lại chứa đồng thời các lớp hợp lệ (624 `with_mask` và 157 `without_mask`).
  - Mất cân bằng lớp mạnh (~4.5:1 nghiêng về `with_mask`).
- **Yêu cầu báo cáo (`lab_des.txt`)**: Độ dài 5–10 trang, bắt buộc có đủ 8 mục:
  1. Giới thiệu bài toán
  2. Mô tả dataset
  3. Kiến trúc mô hình dùng
  4. Quy trình huấn luyện
  5. Kết quả đánh giá
  6. Hình minh họa dự đoán
  7. Nhận xét & hạn chế
  8. Đề xuất cải thiện

---

## 4. Các Phương Án Đã Cân Nhắc (Approaches)

| Phương án | Mô tả | Ưu điểm | Đánh đổi / Nhược điểm |
| :--- | :--- | :--- | :--- |
| **Phương án A (Đã chọn)** — YOLO11n (One-stage, Ultralytics) + Streamlit | Fine-tune pretrained YOLO11n (~2.6M tham số), chuyển VOC XML sang YOLO format, chia stratified 70/15/15, dựng web app Streamlit upload ảnh. | Nhẹ, vừa vặn GTX 1650 4GB (train ~5–10 phút), độ chính xác cao trên khuôn mặt nhỏ/đông người, có sẵn biểu đồ đánh giá chuẩn, code gọn dễ bảo trì. | Báo cáo chỉ phân tích 1 họ kiến trúc duy nhất (không có bảng so sánh one-stage vs two-stage). |
| **Phương án B** — So sánh YOLO11n vs Faster R-CNN MobileNetV3-FPN + Streamlit | Train cả 2 mô hình (one-stage & two-stage) trên cùng tập chia dữ liệu để lập bảng so sánh rồi chọn model tốt hơn cho prototype. | Tăng chiều sâu học thuật cho báo cáo nhờ so sánh trực tiếp 2 họ kiến trúc. | Pipeline phức tạp (2 định dạng nhãn/huấn luyện), thời gian train lâu hơn (~25–40 phút trên GTX 1650). |
| **Phương án C** — Thuần PyTorch (`torchvision`) Faster R-CNN + Streamlit | Đọc trực tiếp Pascal VOC XML, tự viết vòng lặp train & tính mAP bằng PyTorch thuần. | Không cần bước convert nhãn, minh họa trực tiếp training loop PyTorch. | Chậm hơn YOLO, nhiều code boilerplate tính metrics/vẽ biểu đồ, dễ tràn 4GB VRAM nếu dùng backbone lớn (ResNet50). |

**Lý do chọn Phương án A**: Người dùng chọn trực tiếp Phương án A vì cân bằng tốt nhất giữa tốc độ huấn luyện trên GTX 1650 4GB, độ chính xác phát hiện khuôn mặt nhỏ/nhiều người, sự gọn gàng của hệ thống và thời gian đầu tư cho phần phân tích lỗi + prototype + báo cáo.

---

## 5. Các Quyết Định Thiết Kế Đã Chốt & Đề Xuất

### Phần người dùng đã chốt trực tiếp
1. **Phân lớp dữ liệu**: Giữ **2 lớp thuần túy** (`0: with_mask`, `1: without_mask`), không gộp `mask_weared_incorrect` vào `without_mask`.
2. **Phạm vi sản phẩm**: Làm trọn bộ gồm cốt lõi (xử lý dữ liệu, huấn luyện, đánh giá, thử nghiệm ảnh mới) + Prototype web upload ảnh (Streamlit) + Bản nháp báo cáo 5–10 trang.
3. **Môi trường chạy**: Huấn luyện trực tiếp trên máy cục bộ (GPU GTX 1650 4GB), tạo môi trường ảo riêng bằng `uv`.
4. **Kiến trúc & công nghệ**: Phương án A — **YOLO11n (Ultralytics)** + **Streamlit**.

### Phần người thiết kế đề xuất (đánh dấu rõ để người dùng kiểm tra khi duyệt)
1. **Chiến lược lọc `mask_weared_incorrect` (đề xuất của tôi)**:
   - Xóa **21 ảnh** chỉ chứa duy nhất lớp `mask_weared_incorrect`.
   - Giữ **832 ảnh** còn lại và loại bỏ các bounding box `mask_weared_incorrect` khỏi 76 ảnh có lẫn lớp này (bảo toàn trọn vẹn 3.232 `with_mask` và 717 `without_mask`, tránh mất ~22% mẫu lớp thiểu số).
   - Ghi nhận rõ rủi ro "nhiễu background nhẹ tại các khuôn mặt đeo sai bị bỏ nhãn" vào mục *Nhận xét & hạn chế* của báo cáo.
2. **Chiến lược chia dữ liệu (đề xuất của tôi)**:
   - Chia **Stratified 70% Train / 15% Val / 15% Test** (cố định `seed=42`) dựa trên việc ảnh có chứa lớp thiểu số `without_mask` hay không, đảm bảo tỷ lệ `without_mask` đồng đều giữa 3 tập.
   - Đọc kích thước ảnh thực tế từ file `.png` (hoặc đối chiếu với XML `<size>`) và clamp tọa độ bbox về `[0, width/height]` khi chuyển sang tọa độ chuẩn hóa YOLO để tránh lỗi nhãn tràn biên.
   - Dữ liệu đã chuyển đổi lưu vào thư mục mới (ví dụ `dataset_yolo/`), **không chỉnh sửa hay xóa dữ liệu gốc** trong `data/`.
3. **Nguồn "ảnh mới" cho Mục 3 (đề xuất của tôi)**:
   - Sử dụng tập **Test 15% (~125 ảnh)** hoàn toàn tách biệt khỏi quá trình train/val để đánh giá định lượng cuối cùng và trích xuất các ca điển hình (đúng tốt, ảnh đông người, khuôn mặt nhỏ, lỗi FP/FN).
   - Ngoài ra, hỗ trợ thư mục `test_new_images/` để người dùng có thể bỏ thêm ảnh thực tế ngoài dataset (nếu có) và chạy lại script inference bất cứ lúc nào; nếu chưa có ảnh ngoài khi chạy tự động, script sẽ chọn một tập con ảnh tiêu biểu từ tập Test độc lập + ghi rõ nguồn ảnh trong báo cáo.
4. **Định dạng & công cụ sinh báo cáo (đề xuất của tôi)**:
   - Xuất báo cáo dạng **Word (`.docx`)** bằng `python-docx` (đồng thời có thể giữ nguồn nội dung hoặc script sinh báo cáo để dễ tái tạo), đặt tại `report/BaoCao_Lab_MaskDetection.docx`, cấu trúc rõ ràng 8 mục đúng chuẩn 5–10 trang (cỡ chữ 12–13pt, giãn dòng 1.15–1.5, bảng biểu và hình ảnh có caption đánh số).
5. **Phiên bản Python trong `.venv` (đề xuất của tôi)**:
   - Pin Python `3.12` thông qua `uv` (`pyproject.toml` + `.venv`) và cài PyTorch bản CUDA tương thích GTX 1650 (ví dụ `cu124` hoặc `cu121`).

---

## 6. Cấu Trúc Dự Kiến & Luồng Dữ Liệu

```text
object_detection/
├── data/                         # Dữ liệu gốc (chỉ đọc, không sửa)
│   ├── images/                   # 853 ảnh .png
│   └── annotations/              # 853 file Pascal VOC .xml
├── dataset_yolo/                 # Dữ liệu sau khi lọc 2 lớp & convert YOLO (sinh tự động)
│   ├── images/{train,val,test}/
│   ├── labels/{train,val,test}/
│   └── data.yaml
├── src/
│   ├── prepare_dataset.py        # Lọc 2 lớp, thống kê EDA, chia stratified 70/15/15, convert YOLO
│   ├── train.py                  # Huấn luyện YOLO11n trên GPU, lưu best.pt & log
│   ├── evaluate.py               # Đánh giá trên tập test, xuất metrics JSON, phân tích lỗi FP/FN & ảnh minh họa
│   ├── predict_new.py            # Chạy dự đoán trên ảnh mới (thư mục bất kỳ)
│   └── generate_report.py        # Tổng hợp số liệu, biểu đồ, ảnh thật vào file .docx (5–10 trang)
├── app.py                        # Ứng dụng prototype Streamlit (upload ảnh, chỉnh ngưỡng, xem kết quả & thống kê)
├── runs/                         # Kết quả huấn luyện & đánh giá từ Ultralytics + artifacts
├── report/
│   └── BaoCao_Lab_MaskDetection.docx
├── pyproject.toml                # Cấu hình dự án & dependencies cho uv
└── README.md                     # Hướng dẫn chạy lại toàn bộ pipeline & prototype
```

### Giao diện Prototype Streamlit (`app.py`)
- **Sidebar / Thanh điều khiển**:
  - Thanh trượt điều chỉnh `Confidence threshold` (mặc định `0.25`) và `IoU threshold` (mặc định `0.45`).
  - Nút chọn ảnh mẫu nhanh (từ tập test) bên cạnh khung upload ảnh `.jpg/.png/.webp` của người dùng.
- **Khu vực hiển thị chính**:
  - Cột trái: Ảnh gốc.
  - Cột phải: Ảnh sau khi dò tìm (khung màu xanh lá cho `with_mask`, màu đỏ cho `without_mask`, kèm nhãn và độ tin cậy).
  - Bên dưới: Thẻ thống kê nhanh (Tổng số khuôn mặt phát hiện, số `with_mask`, số `without_mask`, thời gian xử lý ms) + bảng chi tiết từng bounding box.

---

## 7. Phần Giao Cho Người Triển Khai (Left to the Builder)

Người lập kế hoạch và triển khai tự quyết các chi tiết kỹ thuật sau trong phạm vi ràng buộc đã nêu:
- Siêu tham số huấn luyện chi tiết cho YOLO11n (`epochs`, `patience` cho early stopping, `batch`, `lr0`, `optimizer`, chiến lược data augmentation như mosaic/hsv/flip, và cân chỉnh `cls`/class-weighting nếu cần để cải thiện Recall lớp `without_mask`).
- Cách tổ chức hàm nội bộ trong các script `src/*.py` và định dạng file JSON trung gian lưu thống kê dataset / metrics đánh giá để `generate_report.py` đọc tự động.
- Bố cục chi tiết của từng biểu đồ EDA (phân bố lớp, phân bố số khuôn mặt/ảnh, kích thước bounding box) và lưới ảnh minh họa (ảnh dự đoán đúng, ảnh đông người, ảnh dự đoán sai) đưa vào báo cáo.
- Thiết kế giao diện CSS/layout chi tiết của Streamlit và định dạng kiểu dáng (font, màu bảng, header/footer) của file `.docx` miễn đảm bảo sạch đẹp, dễ đọc và nằm trong khoảng 5–10 trang.
