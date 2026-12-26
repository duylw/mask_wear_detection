# Mask Detection Object Detection Lab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Workspace notes:** This directory is not a git repository (skip `using-git-worktrees` and git commit steps). Use `pytest` for deterministic data-prep logic (Task 2), and concrete verification commands + real output checks for environment setup, GPU training, evaluation, Streamlit prototype, and `.docx` report generation.

**Goal:** Build a complete end-to-end 2-class face mask Object Detection lab (`with_mask`, `without_mask`) using YOLO11n on a local GTX 1650 (4GB VRAM) managed with `uv`, including test-set & new-image error analysis, a Streamlit upload prototype, and a 5–10 page Vietnamese `.docx` lab report populated with real experimental results.

**Architecture:** A modular Python pipeline under `src/` separates dataset cleaning/conversion (`prepare_dataset.py`), GPU training (`train.py`), unseen test evaluation & error analysis (`evaluate.py`), new-image inference (`predict_new.py`), and `.docx` report assembly (`generate_report.py`), communicating through structured JSON and image artifacts under `artifacts/` and `runs/`. A standalone Streamlit app (`app.py`) loads `runs/detect/mask_yolo11n/weights/best.pt` for interactive image upload and detection.

**Tech Stack:** `uv` (Python 3.12), PyTorch (CUDA 12.x), `ultralytics` (YOLO11n), OpenCV, Pillow, Matplotlib/Seaborn, scikit-learn, Streamlit, `python-docx`, `pytest`.

**Spec:** [2026-12-26-mask-detection-lab-design.md](file:///d:/UIT/XLA/lab/object_detection/docs/design/2026-12-26-mask-detection-lab-design.md)

## Global Constraints

- **Classes:** Strictly 2 pure classes: `0: with_mask`, `1: without_mask`. Never merge `mask_weared_incorrect` into `without_mask`.
- **Filtering rule:** Drop the 21 images containing *only* `mask_weared_incorrect`; keep the remaining 832 images and strip `mask_weared_incorrect` boxes from the 76 mixed images (preserving all 3,232 `with_mask` and 717 `without_mask` boxes).
- **Source data immutability:** Never modify, rename, or delete anything inside `data/`. Write converted dataset to `dataset_yolo/`.
- **Split & Reproducibility:** Stratified 70% Train / 15% Val / 15% Test with `seed=42`, strictly zero image overlap across splits.
- **Hardware:** Local Windows machine with `NVIDIA GeForce GTX 1650 (4GB VRAM)`. Keep training VRAM-safe (`imgsz=640`, `batch=8`, `amp=True`, `workers=2`).
- **Environment:** Managed with `uv` in a local `.venv` pinned to Python 3.12 (`pyproject.toml` + `.python-version`).
- **Report:** Vietnamese Word document at `report/BaoCao_Lab_MaskDetection.docx`, 5–10 pages, containing all 8 required sections from `lab_des.txt` with real metrics, charts, and prediction figures (zero fabricated numbers).

## Review Focus

1. **Out-of-bounds or mismatched XML bbox coordinates** (`xmin < 0`, `xmax > actual_width`, or XML `<size>` differing from actual PNG dimensions) → must read actual image dimensions, clamp coordinates to `[0, W]`/`[0, H]`, and drop degenerate boxes (`w <= 0` or `h <= 0`). *(Pinned in Task 2 unit test)*
2. **Data leakage across splits or accidental mutation of `data/`** → train/val/test filename sets must be strictly disjoint, sum to 832 images, and leave `data/` at 853 images + 853 XMLs. *(Pinned in Task 2 unit test & CLI verification)*
3. **Windows multiprocessing & 4GB VRAM OOM during training** → `src/train.py` must guard execution under `if __name__ == "__main__":`, use `batch=8`, `workers=2`, `amp=True`, and verify real GPU execution on GTX 1650. *(Pinned in Task 3 verification)*
4. **Non-RGB images (RGBA PNGs, grayscale) or zero-detection images** in `predict_new.py` and `app.py` → must convert inputs to RGB cleanly, handle 0 detections without division-by-zero or empty-table crashes, and ignore non-image files in input folders. *(Pinned in Task 4 & Task 5 verification)*
5. **Missing weights or missing/stale metrics artifacts** → `app.py` must show a clear Vietnamese message when `best.pt` is absent; `generate_report.py` must fail loudly with missing file paths rather than emitting placeholder/fake numbers. *(Pinned in Task 5 & Task 6 verification)*

---

## File Structure

| File | Responsibility |
| :--- | :--- |
| `.python-version` | Pin Python `3.12` for `uv`. |
| `pyproject.toml` | Project metadata, PyTorch CUDA index config, and runtime/dev dependencies for `uv`. |
| `src/__init__.py` | Marks `src` as a package. |
| `src/prepare_dataset.py` | Parse Pascal VOC XMLs, filter 2 pure classes, compute EDA stats & charts, perform stratified 70/15/15 split, write `dataset_yolo/` and `artifacts/eda/dataset_stats.json`. |
| `tests/test_prepare_dataset.py` | Unit tests for XML filtering, bbox clamping/normalization, and disjoint stratified splitting. |
| `src/train.py` | Train `yolo11n.pt` on `dataset_yolo/data.yaml` with GTX 1650-safe config; save `artifacts/train_summary.json`. |
| `src/evaluate.py` | Evaluate `best.pt` on unseen `test` split; export metrics, confusion matrix/PR curves, FP/FN error analysis JSON, and annotated success/crowded/error visual grids to `artifacts/eval/`. |
| `src/predict_new.py` | Run inference on `test_new_images/` (or curated unseen test fallback if empty), save annotated green/red bbox images and `artifacts/new_images/predictions_summary.json`. |
| `app.py` | Streamlit web prototype: image upload + sample picker, confidence/IoU sliders, side-by-side result, per-class counts, inference latency, and detection table. |
| `src/generate_report.py` | Read all JSON & image artifacts and build `report/BaoCao_Lab_MaskDetection.docx` with all 8 required sections (5–10 pages). |
| `README.md` | Clear Vietnamese/English instructions to reproduce every step with `uv` and launch the Streamlit app. |

---

### Task 1: Project Environment Setup (`uv` + Python 3.12 + PyTorch CUDA)

**Files:**
- Create: `.python-version`
- Create: `pyproject.toml`
- Create: `src/__init__.py`

**Interfaces:**
- Consumes: System `uv` (`0.9.9`) and NVIDIA GTX 1650 CUDA driver.
- Produces: Local `.venv` runnable via `uv run ...` with CUDA-enabled `torch`, `torchvision`, `ultralytics`, `opencv-python`, `pillow`, `matplotlib`, `seaborn`, `scikit-learn`, `streamlit`, `python-docx`, `pyyaml`, `pytest`.

- [ ] **Step 1: Create `.python-version`, `pyproject.toml`, and `src/__init__.py`**
  - `.python-version`: `3.12`
  - `pyproject.toml`: Configure `requires-python = ">=3.12,<3.13"`, dependencies (`torch`, `torchvision`, `ultralytics`, `opencv-python`, `pillow`, `matplotlib`, `seaborn`, `scikit-learn`, `streamlit`, `python-docx`, `pyyaml`, `pandas`), dev dependency (`pytest`), and `[[tool.uv.index]]` pointing `torch` & `torchvision` to PyTorch CUDA wheel index `https://download.pytorch.org/whl/cu124` (with `explicit = true` and `[tool.uv.sources]`).
  - `src/__init__.py`: empty file.

- [ ] **Step 2: Sync environment with `uv`**
  - Run: `uv sync`
  - Expected: Creates `.venv` with Python 3.12 and installs all packages without error.

- [ ] **Step 3: Verify GPU CUDA availability and key imports**
  - Run: `uv run python -c "import torch, ultralytics, cv2, streamlit, docx, sklearn, pytest; print('Torch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'); print('Ultralytics:', ultralytics.__version__)"`
  - Expected: `CUDA: True` and `Device: NVIDIA GeForce GTX 1650`, exit code `0`.

---

### Task 2: Data Cleaning, Stratified Split, YOLO Conversion & EDA (`src/prepare_dataset.py`)

**Files:**
- Create: `src/prepare_dataset.py`
- Create: `tests/test_prepare_dataset.py`

**Interfaces:**
- Consumes: `data/images/*.png` and `data/annotations/*.xml` (read-only).
- Produces:
  - Pure helper functions in `src/prepare_dataset.py`:
    - `CLASS_MAP: dict[str, int] = {"with_mask": 0, "without_mask": 1}`
    - `parse_voc_xml(xml_path: Path, img_width: int, img_height: int) -> tuple[list[tuple[int, float, float, float, float]], dict[str, int]]`
      (returns YOLO normalized boxes `(cls_id, cx, cy, w, h)` for valid 2 classes only, plus raw class counts in that XML)
    - `stratified_split_records(records: list[dict], seed: int = 42, train_ratio: float = 0.70, val_ratio: float = 0.15) -> dict[str, list[dict]]`
      (stratifies by `has_without_mask` boolean; returns `{"train": [...], "val": [...], "test": [...]}`)
    - `prepare_dataset(data_dir: Path = Path("data"), out_dir: Path = Path("dataset_yolo"), eda_dir: Path = Path("artifacts/eda"), seed: int = 42) -> dict`
  - Generated files on disk:
    - `dataset_yolo/images/{train,val,test}/*.png`
    - `dataset_yolo/labels/{train,val,test}/*.txt`
    - `dataset_yolo/data.yaml` (absolute or clean relative `path`, `train: images/train`, `val: images/val`, `test: images/test`, `names: {0: with_mask, 1: without_mask}`)
    - `artifacts/eda/dataset_stats.json` (keys: `raw_images`, `raw_class_counts`, `dropped_only_incorrect_images`, `mixed_incorrect_images_kept`, `clean_images`, `clean_class_counts`, `splits` with per-split `images` & `boxes` per class, `bbox_area_summary`, `seed`)
    - `artifacts/eda/class_distribution.png` (before vs after cleaning bar chart)
    - `artifacts/eda/split_distribution.png` (train/val/test image & class counts)
    - `artifacts/eda/bbox_size_distribution.png` (relative bbox width/height scatter or histogram)

- [ ] **Step 1: Write unit tests in `tests/test_prepare_dataset.py`**
  - `test_parse_voc_xml_filters_incorrect_and_clamps_out_of_bounds`: Creates a temp XML containing `with_mask`, `without_mask` (with `xmin=-5, xmax=520` on a `500x400` image), `mask_weared_incorrect`, and a degenerate box (`xmin=100, xmax=100`). Asserts only 2 valid YOLO boxes returned, all normalized coords strictly in `[0.0, 1.0]` with `w > 0, h > 0`, and raw counts include `mask_weared_incorrect: 1`.
  - `test_stratified_split_disjoint_and_reproducible`: Creates 100 synthetic records (30 with `has_without_mask=True`, 70 `False`). Asserts `train=70, val=15, test=15`, zero filename overlap between any pair of splits, `without_mask` ratio within ±5% across splits, and identical output across two calls with `seed=42`.

- [ ] **Step 2: Run tests to verify they fail**
  - Run: `uv run pytest tests/test_prepare_dataset.py -v`
  - Expected: FAIL (`ModuleNotFoundError` or `ImportError`).

- [ ] **Step 3: Implement `src/prepare_dataset.py`**
  - Implement `parse_voc_xml`, `stratified_split_records`, EDA plotting helpers (`matplotlib`/`seaborn` with clear Vietnamese/English labels, 150+ DPI), and `prepare_dataset` with CLI entrypoint (`if __name__ == "__main__":`).
  - Ensure `prepare_dataset` cleans existing `dataset_yolo/` before writing so re-runs are idempotent, reads actual image dimensions via `PIL.Image.open(img_path).size`, and never modifies `data/`.

- [ ] **Step 4: Run unit tests to verify they pass**
  - Run: `uv run pytest tests/test_prepare_dataset.py -v`
  - Expected: 2 passed.

- [ ] **Step 5: Execute `src/prepare_dataset.py` on real `data/` and verify outputs**
  - Run: `uv run python src/prepare_dataset.py`
  - Verify with a one-liner:
    - `data/images` still has 853 files, `data/annotations` still has 853 files.
    - `dataset_yolo` has exactly `832` images total across `train`/`val`/`test`, zero overlapping filenames, `3232` class-0 labels and `717` class-1 labels, and all label coordinates within `[0, 1]`.
    - `dataset_yolo/data.yaml`, `artifacts/eda/dataset_stats.json`, and all 3 EDA `.png` charts exist and are non-empty.

---

### Task 3: YOLO11n Training Pipeline on GTX 1650 (`src/train.py`)

**Files:**
- Create: `src/train.py`

**Interfaces:**
- Consumes: `dataset_yolo/data.yaml` (from Task 2).
- Produces:
  - `train_model(data_yaml: Path = Path("dataset_yolo/data.yaml"), epochs: int = 80, imgsz: int = 640, batch: int = 8, patience: int = 20, seed: int = 42, project: Path = Path("runs/detect"), name: str = "mask_yolo11n") -> dict`
  - Best weights at `runs/detect/mask_yolo11n/weights/best.pt`
  - Ultralytics training artifacts (`results.csv`, `results.png`, `train_batch*.jpg`)
  - Structured summary at `artifacts/train_summary.json` (keys: `model_name`, `weights_path`, `device`, `gpu_name`, `imgsz`, `batch`, `epochs_configured`, `epochs_completed`, `patience`, `seed`, `train_time_sec`, `best_val_metrics`, `results_png_path`)

- [ ] **Step 1: Implement `src/train.py`**
  - Load `YOLO("yolo11n.pt")` and train with GTX 1650-safe settings: `data=str(data_yaml)`, `epochs=epochs`, `imgsz=imgsz`, `batch=batch`, `patience=patience`, `device=0` (fallback to `"cpu"` only if CUDA unavailable, raising warning), `amp=True`, `workers=2`, `seed=seed`, `deterministic=True`, `project=str(project)`, `name=name`, `exist_ok=True`, `plots=True`.
  - Parse `runs/detect/mask_yolo11n/results.csv` after training to record `epochs_completed` and best validation mAP@0.5 / mAP@0.5:0.95 / Precision / Recall into `artifacts/train_summary.json`.
  - Guard CLI entrypoint with `if __name__ == "__main__":` (required on Windows for PyTorch `workers > 0`) and expose `--epochs`, `--batch`, `--imgsz` via `argparse`.

- [ ] **Step 2: Run full training on GTX 1650 and verify real outputs**
  - Run: `uv run python src/train.py`
  - Expected:
    - Completes cleanly on GTX 1650 without CUDA OOM.
    - `runs/detect/mask_yolo11n/weights/best.pt` exists.
    - `runs/detect/mask_yolo11n/results.png` and `artifacts/train_summary.json` exist.
    - Validation `mAP@0.5 >= 0.75` (print `artifacts/train_summary.json` to inspect exact numbers).

---

### Task 4: Test-Set Evaluation, Error Analysis & New-Image Inference (`src/evaluate.py`, `src/predict_new.py`)

**Files:**
- Create: `src/evaluate.py`
- Create: `src/predict_new.py`
- Create: `test_new_images/README.txt`

**Interfaces:**
- Consumes:
  - `runs/detect/mask_yolo11n/weights/best.pt` (from Task 3)
  - `dataset_yolo/data.yaml` and `dataset_yolo/{images,labels}/test/` (from Task 2)
- Produces:
  - Shared drawing helper in `src/predict_new.py` (reused by `app.py`):
    - `CLASS_COLORS_BGR: dict[int, tuple[int, int, int]] = {0: (40, 180, 60), 1: (40, 40, 220)}` (green for `with_mask`, red for `without_mask`)
    - `run_inference_on_image(model: YOLO, image_rgb: np.ndarray, conf: float = 0.25, iou: float = 0.45) -> tuple[np.ndarray, list[dict], float]`
      (takes RGB `HxWx3` uint8 numpy array, returns `(annotated_rgb, detections, latency_ms)` where each detection dict has `class_id`, `class_name`, `confidence`, `bbox_xyxy`)
    - `load_image_rgb(path_or_bytes) -> np.ndarray` (handles RGBA, grayscale, EXIF orientation via `ImageOps.exif_transpose` + `.convert("RGB")`)
  - Evaluation artifacts in `artifacts/eval/`:
    - `test_metrics.json` (overall & per-class `precision`, `recall`, `f1`, `map50`, `map50_95`, `avg_inference_ms`, `fps`, `num_test_images`)
    - `confusion_matrix.png`, `confusion_matrix_normalized.png`, `BoxPR_curve.png` (or `PR_curve.png`), `BoxF1_curve.png` (or `F1_curve.png`) copied/saved with deterministic filenames (`confusion_matrix.png`, `pr_curve.png`, `f1_curve.png`)
    - `error_analysis.json` (per-class TP/FP/FN at `conf=0.25, iou=0.50`, list of top error images with counts, summary of error causes)
    - `grid_success.png` (4 well-predicted test images), `grid_crowded.png` (4 multi-face/crowded test images), `grid_errors.png` (4 images with FP/FN showing GT vs Pred side-by-side or clearly labeled)
  - New-image artifacts in `artifacts/new_images/`:
    - Annotated `.png`/`.jpg` prediction outputs
    - `predictions_summary.json` (records `source_mode`: `"user_new_images"` or `"unseen_test_showcase"`, per-image detection counts & latency, and `grid_new_images.png` collage for the report)

- [ ] **Step 1: Implement `src/predict_new.py` and `test_new_images/README.txt`**
  - Implement `load_image_rgb` (safe RGB conversion + EXIF transpose), `run_inference_on_image` (clean OpenCV rendering with green/red boxes, readable labels, safe handling of 0 detections), and CLI `predict_folder(weights, source, out_dir, conf, iou)`.
  - If `test_new_images/` has valid image files (`.jpg`, `.jpeg`, `.png`, `.webp`), run on all of them (ignoring non-image files like `README.txt`); otherwise automatically pick 6 diverse unseen images from `dataset_yolo/images/test/` (varied face counts/sizes) as the showcase set and record `source_mode = "unseen_test_showcase"` in `predictions_summary.json`.
  - Generate `artifacts/new_images/grid_new_images.png` (2x3 visual collage with filename + detected counts in each subplot title).

- [ ] **Step 2: Implement `src/evaluate.py`**
  - Run `model.val(data=..., split="test", imgsz=640, batch=8, device=0, project="runs/detect", name="mask_yolo11n_test", exist_ok=True, plots=True)`.
  - Extract overall & per-class metrics + inference speed (ms/img, FPS) into `artifacts/eval/test_metrics.json`, and normalize/copy Ultralytics curve PNGs into `artifacts/eval/{confusion_matrix.png, pr_curve.png, f1_curve.png}`.
  - Run greedy IoU=0.50 matching at `conf=0.25` across all `dataset_yolo/images/test/` images against ground truth labels to compute exact TP/FP/FN per class, select 4 clean success images, 4 crowded images (>= 5 faces), and 4 highest-error images, and save `artifacts/eval/error_analysis.json`, `grid_success.png`, `grid_crowded.png`, and `grid_errors.png`.

- [ ] **Step 3: Run `src/evaluate.py` and `src/predict_new.py` and verify outputs**
  - Run: `uv run python src/evaluate.py`
  - Run: `uv run python src/predict_new.py`
  - Also run a quick edge-case smoke check on `load_image_rgb` & `run_inference_on_image` with a synthetic RGBA `(128, 128, 4)` image, grayscale `(128, 128)` image, and solid-black `(256, 256, 3)` zero-detection image.
  - Expected: All JSON & PNG artifacts in `artifacts/eval/` and `artifacts/new_images/` exist and are non-empty; smoke check returns 0 detections on blank image without error.

---

### Task 5: Streamlit Prototype Application (`app.py`)

**Files:**
- Create: `app.py`

**Interfaces:**
- Consumes:
  - `runs/detect/mask_yolo11n/weights/best.pt`
  - `load_image_rgb`, `run_inference_on_image` from `src/predict_new.py`
  - Sample images from `dataset_yolo/images/test/` (up to 8 curated samples for quick demo)
- Produces:
  - Interactive Streamlit web app launchable via `uv run streamlit run app.py`

- [ ] **Step 1: Implement `app.py`**
  - Page config: title `"Phát Hiện Đeo Khẩu Trang (YOLO11n)"`, wide layout.
  - `@st.cache_resource` loader for `YOLO(weights_path)`; if `best.pt` does not exist, display `st.error(...)` in Vietnamese instructing the user to run `uv run python src/train.py` first and call `st.stop()`.
  - Sidebar:
    - `Confidence threshold` slider (`0.05`–`0.95`, default `0.25`, step `0.05`)
    - `IoU threshold` slider (`0.10`–`0.95`, default `0.45`, step `0.05`)
    - Input mode radio: `"Tải ảnh lên"` (file uploader `.jpg/.jpeg/.png/.webp`) or `"Chọn ảnh mẫu (tập Test)"` (dropdown of up to 8 test images).
  - Main area:
    - 2-column side-by-side display: Original image (left) vs Annotated image (right, green=`with_mask`, red=`without_mask`).
    - 4 metric cards: Tổng khuôn mặt, Đeo khẩu trang (`with_mask`), Không đeo khẩu trang (`without_mask`), Thời gian xử lý (ms).
    - Expandable/visible DataFrame table listing each detection (`STT`, `Lớp`, `Độ tin cậy`, `Bounding Box [x1, y1, x2, y2]`), or a friendly info message if 0 faces detected.

- [ ] **Step 2: Verify Streamlit app syntax, imports, and headless boot**
  - Run: `uv run python -m py_compile app.py`
  - Run a brief headless Streamlit startup check (start `uv run streamlit run app.py --server.headless true --server.port 8501`, verify HTTP 200 on `http://localhost:8501/_stcore/health`, then cleanly terminate the process).
  - Expected: `py_compile` exits `0`, health endpoint returns `ok` (HTTP 200).

---

### Task 6: Automated 5–10 Page `.docx` Lab Report & Documentation (`src/generate_report.py`, `README.md`)

**Files:**
- Create: `src/generate_report.py`
- Create: `README.md`

**Interfaces:**
- Consumes (strictly validated — fail loudly if any file is missing):
  - `artifacts/eda/dataset_stats.json` + `artifacts/eda/{class_distribution.png, split_distribution.png, bbox_size_distribution.png}`
  - `artifacts/train_summary.json` + `runs/detect/mask_yolo11n/results.png`
  - `artifacts/eval/test_metrics.json` + `artifacts/eval/error_analysis.json` + `artifacts/eval/{confusion_matrix.png, pr_curve.png, f1_curve.png, grid_success.png, grid_crowded.png, grid_errors.png}`
  - `artifacts/new_images/predictions_summary.json` + `artifacts/new_images/grid_new_images.png`
- Produces:
  - `report/BaoCao_Lab_MaskDetection.docx` (formatted Vietnamese report, 5–10 pages, all 8 sections from `lab_des.txt` + brief Prototype appendix/subsection)
  - `README.md` (project overview, directory tree, `uv` reproduction commands for all 5 scripts + Streamlit launch)

- [ ] **Step 1: Implement `src/generate_report.py`**
  - Validate existence of every required JSON & PNG artifact up front; raise `FileNotFoundError` listing all missing files if any are absent.
  - Build `report/BaoCao_Lab_MaskDetection.docx` using `python-docx` with clean academic styling (Times New Roman / Calibri 12pt, 1.15–1.3 line spacing, numbered headings, styled header-shaded tables, centered figures with numbered Vietnamese captions):
    1. **Giới thiệu bài toán** (bối cảnh, mục tiêu 2 lớp `with_mask` / `without_mask`, ứng dụng thực tế & thách thức).
    2. **Mô tả dataset** (853 ảnh gốc → lọc `mask_weared_incorrect` giữ 832 ảnh & 2 lớp thuần túy, bảng thống kê trước/sau lọc & phân chia 70/15/15, chèn 3 biểu đồ EDA).
    3. **Kiến trúc mô hình dùng** (YOLO11n one-stage anchor-free: Backbone C3k2/SPPF/C2PSA, Neck PAN-FPN, Decoupled Head, lý do chọn phù hợp GTX 1650 4GB & bảng so sánh ngắn với các phương án cân nhắc).
    4. **Quy trình huấn luyện** (môi trường `uv` Python 3.12 + PyTorch CUDA + GTX 1650, bảng siêu tham số thật từ `train_summary.json`, augmentation, chèn `results.png` loss/mAP curves).
    5. **Kết quả đánh giá** (bảng metrics tổng thể và từng lớp trên tập Test độc lập: Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95, thời gian suy luận & FPS; chèn Confusion Matrix và PR/F1 curves).
    6. **Hình minh họa dự đoán** (chèn `grid_success.png`, `grid_crowded.png`, `grid_errors.png`, `grid_new_images.png` kèm phân tích từng nhóm ca, và giới thiệu ngắn ứng dụng prototype Streamlit).
    7. **Nhận xét & hạn chế** (phân tích dựa trên `error_analysis.json`: mất cân bằng lớp 4.5:1, nhiễu background nhẹ do 76 ảnh có khuôn mặt đeo sai bị bỏ nhãn, khuôn mặt rất nhỏ/nghiêng/bị che khuất, phạm vi 1 kiến trúc).
    8. **Đề xuất cải thiện** (xử lý mất cân bằng lớp bằng copy-paste/oversampling/class weighting, nâng kích thước ảnh hoặc model `yolo11s`, mở rộng bài toán 3 lớp, tối ưu triển khai ONNX/TensorRT & webcam real-time).

- [ ] **Step 2: Write `README.md`**
  - Document prerequisites (`uv`, NVIDIA GPU), exact commands (`uv sync`, `uv run python src/prepare_dataset.py`, `uv run python src/train.py`, `uv run python src/evaluate.py`, `uv run python src/predict_new.py`, `uv run python src/generate_report.py`, `uv run streamlit run app.py`), and where outputs/report are saved.

- [ ] **Step 3: Generate and verify `report/BaoCao_Lab_MaskDetection.docx`**
  - Run: `uv run python src/generate_report.py`
  - Verify via Python inspection script using `python-docx`:
    - File exists and is non-empty.
    - All 8 required section headings are present.
    - Contains `>= 4` tables and `>= 7` embedded inline images.
    - Word count is in a healthy range for a 5–10 page illustrated technical report (`>= 1800` words with 8–10 embedded figures & tables).
    - Zero `"TBD"`, `"TODO"`, or `"placeholder"` strings anywhere in paragraphs or table cells.
