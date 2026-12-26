"""Generate the 5-10 page Vietnamese Word (.docx) lab report from real experiment artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


REQUIRED_FILES = [
    Path("artifacts/eda/dataset_stats.json"),
    Path("artifacts/eda/class_distribution.png"),
    Path("artifacts/eda/split_distribution.png"),
    Path("artifacts/eda/bbox_size_distribution.png"),
    Path("artifacts/train_summary.json"),
    Path("artifacts/eval/training_curves.png"),
    Path("artifacts/eval/test_metrics.json"),
    Path("artifacts/eval/error_analysis.json"),
    Path("artifacts/eval/confusion_matrix.png"),
    Path("artifacts/eval/pr_curve.png"),
    Path("artifacts/eval/f1_curve.png"),
    Path("artifacts/eval/grid_success.png"),
    Path("artifacts/eval/grid_crowded.png"),
    Path("artifacts/eval/grid_errors.png"),
    Path("artifacts/new_images/predictions_summary.json"),
    Path("artifacts/new_images/grid_new_images.png"),
]


def _validate_artifacts() -> None:
    missing = [str(p) for p in REQUIRED_FILES if not p.exists() or p.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(
            "Thiếu các artifact bắt buộc để sinh báo cáo (không dùng số liệu giả):\n- "
            + "\n- ".join(missing)
        )


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill_hex)
    tc_pr.append(shd)


def _add_styled_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    caption: str | None = None,
) -> None:
    if caption:
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_before = Pt(6)
        p_cap.paragraph_format.space_after = Pt(3)
        r = p_cap.add_run(caption)
        r.bold = True
        r.font.size = Pt(10.5)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for idx, text in enumerate(headers):
        cell = table.rows[0].cells[idx]
        _set_cell_shading(cell, "1F4E79")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(255, 255, 255)

    for r_idx, row_vals in enumerate(rows, start=1):
        fill = "F2F6FA" if r_idx % 2 == 0 else "FFFFFF"
        for c_idx, val in enumerate(row_vals):
            cell = table.rows[r_idx].cells[c_idx]
            _set_cell_shading(cell, fill)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(val))
            run.font.size = Pt(10)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)


def _add_figure(doc: Document, img_path: Path, caption: str, width_inches: float = 5.7) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.add_run().add_picture(str(img_path), width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(10)
    r.font.color.rgb = RGBColor(60, 60, 60)


def _add_body(doc: Document, text: str) -> None:
    p = doc.add_paragraph(text)
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.space_after = Pt(5)


def _add_bullet(doc: Document, lead: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(3)
    r_lead = p.add_run(lead)
    r_lead.bold = True
    p.add_run(text)


def generate_report(out_path: Path = Path("report/BaoCao_Lab_MaskDetection.docx")) -> Path:
    """Assemble the complete 5-10 page Vietnamese Word report from verified artifacts."""
    _validate_artifacts()

    ds = json.loads(Path("artifacts/eda/dataset_stats.json").read_text(encoding="utf-8"))
    tr = json.loads(Path("artifacts/train_summary.json").read_text(encoding="utf-8"))
    ev = json.loads(Path("artifacts/eval/test_metrics.json").read_text(encoding="utf-8"))
    err = json.loads(Path("artifacts/eval/error_analysis.json").read_text(encoding="utf-8"))
    new_pred = json.loads(Path("artifacts/new_images/predictions_summary.json").read_text(encoding="utf-8"))

    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.95)
        section.right_margin = Inches(0.95)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11.5)

    # Title Header
    p_org = doc.add_paragraph()
    p_org.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_org = p_org.add_run("TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN – ĐHQG TP.HCM\nBÁO CÁO BÀI LAB MÔN XỬ LÝ ẢNH (XLA)")
    r_org.bold = True
    r_org.font.size = Pt(12)
    r_org.font.color.rgb = RGBColor(31, 78, 121)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(10)
    p_title.paragraph_format.space_after = Pt(6)
    r_title = p_title.add_run("XÂY DỰNG MÔ HÌNH OBJECT DETECTION\nPHÁT HIỆN TÌNH TRẠNG ĐEO KHẨU TRANG")
    r_title.bold = True
    r_title.font.size = Pt(16)
    r_title.font.color.rgb = RGBColor(20, 45, 76)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(10)
    r_sub = p_sub.add_run("Mô hình: YOLO11n (Ultralytics) | Phân loại 2 lớp: with_mask & without_mask | Prototype: Streamlit")
    r_sub.italic = True
    r_sub.font.size = Pt(10.5)

    # Thông tin sinh viên & môn học (dạng dòng chữ gọn gàng, căn giữa)
    p_meta = doc.add_paragraph()
    p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_meta.paragraph_format.space_before = Pt(2)
    p_meta.paragraph_format.space_after = Pt(14)
    p_meta.paragraph_format.line_spacing = 1.35

    meta_items = [
        ("Môn học: ", "Xử lý ảnh", "   |   "),
        ("Lớp: ", "CS406.R11", "\n"),
        ("Sinh viên thực hiện: ", "Lương Quang Duy", "   |   "),
        ("MSSV: ", "23520368", ""),
    ]
    for label, value, sep in meta_items:
        r_lbl = p_meta.add_run(label)
        r_lbl.bold = True
        r_lbl.font.size = Pt(10.5)
        r_lbl.font.color.rgb = RGBColor(50, 50, 50)
        r_val = p_meta.add_run(value + sep)
        r_val.font.size = Pt(10.5)
        r_val.font.color.rgb = RGBColor(30, 30, 30)

    # 1. Giới thiệu bài toán
    doc.add_heading("1. Giới thiệu bài toán", level=1)
    _add_body(
        doc,
        "Phát hiện đối tượng (Object Detection) là một trong những bài toán nền tảng của Thị giác máy tính "
        "và Xử lý ảnh, kết hợp đồng thời hai nhiệm vụ: định vị vị trí đối tượng bằng khung bao (bounding box) "
        "và phân loại nhãn của từng đối tượng trong ảnh. Trong bối cảnh y tế cộng đồng, kiểm soát an toàn "
        "tại bệnh viện, nhà máy thực phẩm, phòng sạch hay khu vực đông người, việc tự động giám sát tình trạng "
        "đeo khẩu trang giúp giảm tải nhân lực và hỗ trợ cảnh báo kịp thời."
    )
    _add_body(
        doc,
        "Mục tiêu của bài lab này là xây dựng hoàn chỉnh một hệ thống phát hiện tình trạng đeo khẩu trang trên "
        "ảnh tĩnh với hai lớp đối tượng thuần túy theo yêu cầu đề bài: with_mask (đeo khẩu trang đúng) và "
        "without_mask (không đeo khẩu trang). Hệ thống bao gồm toàn bộ quy trình từ làm sạch dữ liệu, chia tập "
        "huấn luyện/kiểm định/kiểm thử không rò rỉ dữ liệu, tinh chỉnh mô hình YOLO11n trên GPU cá nhân "
        f"({tr['gpu_name']}), đánh giá định lượng và phân tích lỗi chi tiết trên tập ảnh chưa từng thấy, "
        "đồng thời xây dựng một ứng dụng prototype web bằng Streamlit cho phép tải ảnh lên và dò tìm trực quan."
    )
    _add_body(
        doc,
        "Thách thức chính của bài toán nằm ở đặc thù ảnh thực tế ngoài đời: nhiều ảnh có đám đông với hàng chục "
        "khuôn mặt kích thước rất nhỏ, góc chụp nghiêng, điều kiện ánh sáng thay đổi, hiện tượng che khuất một phần "
        "khuôn mặt và sự mất cân bằng lớn giữa số lượng người đeo khẩu trang so với người không đeo khẩu trang."
    )

    # 2. Mô tả dataset
    doc.add_heading("2. Mô tả dataset", level=1)
    _add_body(
        doc,
        f"Bộ dữ liệu gốc trong thư mục data/ gồm {ds['raw_images']} ảnh định dạng PNG kèm {ds['raw_images']} "
        f"tệp nhãn Pascal VOC (.xml), tổng cộng {ds['raw_total_boxes']} bounding box thuộc 3 lớp: "
        f"with_mask ({ds['raw_class_counts'].get('with_mask', 0)}), "
        f"without_mask ({ds['raw_class_counts'].get('without_mask', 0)}) và "
        f"mask_weared_incorrect ({ds['raw_class_counts'].get('mask_weared_incorrect', 0)})."
    )
    _add_body(
        doc,
        "Để tuân thủ chặt chẽ yêu cầu phân loại 2 lớp thuần túy (with_mask và without_mask) mà không làm méo "
        "định nghĩa lớp without_mask, quy trình tiền xử lý áp dụng chiến lược lọc sạch như sau: loại bỏ hoàn toàn "
        f"{ds['dropped_only_incorrect_images']} ảnh chỉ chứa duy nhất nhãn mask_weared_incorrect; giữ lại "
        f"{ds['clean_images']} ảnh hợp lệ (trong đó có {ds['mixed_incorrect_images_kept']} ảnh chứa đồng thời "
        "các lớp hợp lệ và nhãn đeo sai — chỉ lọc bỏ các box mask_weared_incorrect để bảo toàn trọn vẹn 717 mẫu "
        "của lớp thiểu số without_mask). Tọa độ bounding box từ XML được đối chiếu với kích thước ảnh thực tế, "
        "cắt biên (clamp) về [0, W] và [0, H] rồi chuẩn hóa sang định dạng YOLO (cx, cy, w, h)."
    )
    _add_body(
        doc,
        f"Sau khi lọc, bộ dữ liệu sạch gồm {ds['clean_images']} ảnh và {ds['clean_total_boxes']} bounding box "
        f"với tỷ lệ mất cân bằng with_mask : without_mask là {ds['imbalance_ratio_with_to_without']}:1. "
        f"Mỗi ảnh chứa trung bình {ds['faces_per_image']['mean']} khuôn mặt (trung vị {ds['faces_per_image']['median']}, "
        f"tối đa {ds['faces_per_image']['max']} khuôn mặt/ảnh). Đáng chú ý, có tới "
        f"{ds['bbox_area_summary']['small_boxes_pct_lt_1pct_area']}% bounding box có diện tích nhỏ hơn 1% "
        "diện tích ảnh, cho thấy bài toán có tỷ lệ đối tượng nhỏ (small object) rất cao."
    )

    _add_styled_table(
        doc,
        ["Chỉ tiêu thống kê", "Dữ liệu gốc (3 lớp)", "Dữ liệu sạch (2 lớp)"],
        [
            ["Số lượng ảnh", str(ds["raw_images"]), str(ds["clean_images"])],
            ["Bounding box with_mask", str(ds["raw_class_counts"].get("with_mask", 0)), str(ds["clean_class_counts"]["with_mask"])],
            ["Bounding box without_mask", str(ds["raw_class_counts"].get("without_mask", 0)), str(ds["clean_class_counts"]["without_mask"])],
            ["Bounding box mask_weared_incorrect", str(ds["raw_class_counts"].get("mask_weared_incorrect", 0)), "0 (đã lọc bỏ)"],
            ["Tổng số Bounding box", str(ds["raw_total_boxes"]), str(ds["clean_total_boxes"])],
        ],
        caption="Bảng 1: Thống kê bộ dữ liệu trước và sau khi lọc về 2 lớp thuần túy.",
    )

    sp = ds["splits"]
    _add_styled_table(
        doc,
        ["Tập dữ liệu", "Số ảnh", "Ảnh có without_mask", "Box with_mask", "Box without_mask", "Tổng box"],
        [
            ["Train (70%)", str(sp["train"]["images"]), str(sp["train"]["images_with_without_mask"]),
             str(sp["train"]["boxes"]["with_mask"]), str(sp["train"]["boxes"]["without_mask"]), str(sp["train"]["boxes"]["total"])],
            ["Val (15%)", str(sp["val"]["images"]), str(sp["val"]["images_with_without_mask"]),
             str(sp["val"]["boxes"]["with_mask"]), str(sp["val"]["boxes"]["without_mask"]), str(sp["val"]["boxes"]["total"])],
            ["Test (15%)", str(sp["test"]["images"]), str(sp["test"]["images_with_without_mask"]),
             str(sp["test"]["boxes"]["with_mask"]), str(sp["test"]["boxes"]["without_mask"]), str(sp["test"]["boxes"]["total"])],
        ],
        caption="Bảng 2: Phân chia dữ liệu theo chiến lược Stratified Split 70/15/15 (seed=42).",
    )

    _add_figure(doc, Path("artifacts/eda/class_distribution.png"), "Hình 1: Phân bố số lượng bounding box trước và sau khi lọc 2 lớp.")
    _add_figure(doc, Path("artifacts/eda/split_distribution.png"), "Hình 2: Phân bố số ảnh và số lượng bounding box trên 3 tập Train / Val / Test.")
    _add_figure(doc, Path("artifacts/eda/bbox_size_distribution.png"), "Hình 3: Phân bố kích thước tương đối của bounding box và số khuôn mặt trên mỗi ảnh.")

    # 3. Kiến trúc mô hình dùng
    doc.add_heading("3. Kiến trúc mô hình dùng", level=1)
    _add_body(
        doc,
        "Mô hình được lựa chọn là YOLO11n (phiên bản Nano của dòng YOLO11 do Ultralytics phát triển) — một kiến trúc "
        "Object Detection một giai đoạn (one-stage), không dùng hộp neo cố định (anchor-free) với khoảng 2.6 triệu "
        "tham số. YOLO11n phù hợp với cả ràng buộc phần cứng GPU 4GB VRAM (GTX 1650) lẫn đặc thù có nhiều khuôn mặt "
        "kích thước nhỏ nhờ cấu trúc trích xuất và trộn đặc trưng đa tỷ lệ hiện đại:"
    )
    _add_bullet(
        doc,
        "Backbone (C3k2 + SPPF + C2PSA): ",
        "Sử dụng khối C3k2 (Cross Stage Partial với nhân tích chập 3x3 tối ưu) giúp giảm chi phí tính toán nhưng vẫn "
        "giữ độ giàu thông tin đặc trưng; tầng SPPF (Spatial Pyramid Pooling - Fast) tổng hợp ngữ cảnh đa tỷ lệ; "
        "và khối chú ý không gian C2PSA (Cross Stage Partial with Spatial Attention) giúp mạng tập trung tốt hơn vào "
        "các vùng khuôn mặt nhỏ hoặc bị che khuất một phần."
    )
    _add_bullet(
        doc,
        "Neck (PAN-FPN): ",
        "Kết hợp dòng đặc trưng từ trên xuống (FPN) và từ dưới lên (PAN) trên 3 bản đồ đặc trưng (P3/8, P4/16, P5/32), "
        "đưa thông tin ngữ nghĩa sâu kết hợp với độ phân giải không gian cao để phát hiện tốt cả khuôn mặt cận cảnh lẫn đám đông."
    )
    _add_bullet(
        doc,
        "Head (Anchor-Free Decoupled Head): ",
        "Tách riêng nhánh phân loại lớp (Classification — dùng Binary Cross-Entropy) và nhánh hồi quy khung bao "
        "(Regression — dùng CIoU Loss kết hợp Distribution Focal Loss / DFL), tích hợp cơ chế gán nhãn động Task-Aligned Assigner."
    )

    _add_styled_table(
        doc,
        ["Phương án cân nhắc", "Loại kiến trúc", "Ưu điểm nổi bật", "Lý do chọn / không chọn"],
        [
            ["YOLO11n (Đã chọn)", "One-stage, Anchor-free", "Rất nhẹ (~2.6M tham số), tốc độ cao, phát hiện mặt nhỏ tốt, hợp 4GB VRAM", "Chọn làm phương án chính vì tối ưu cả độ chính xác, tốc độ và độ ổn định."],
            ["YOLO11n + Faster R-CNN", "So sánh 2 họ mô hình", "Có bảng so sánh One-stage vs Two-stage trong báo cáo", "Không chọn để tránh phức tạp hóa pipeline và kéo dài thời gian train gấp 3–4 lần."],
            ["Faster R-CNN thuần PyTorch", "Two-stage (torchvision)", "Đọc trực tiếp Pascal VOC XML, minh họa vòng lặp PyTorch thuần", "Không chọn vì suy luận chậm và dễ tràn 4GB VRAM với backbone lớn."],
        ],
        caption="Bảng 3: So sánh các phương án kiến trúc đã cân nhắc cho bài lab.",
    )

    # 4. Quy trình huấn luyện
    doc.add_heading("4. Quy trình huấn luyện", level=1)
    _add_body(
        doc,
        f"Toàn bộ quá trình huấn luyện được thực hiện cục bộ trong môi trường ảo .venv quản lý bằng uv (Python 3.12, "
        f"PyTorch CUDA) trên GPU {tr['gpu_name']}. Thay vì huấn luyện từ đầu (from scratch) dễ quá khớp trên 582 ảnh train, "
        "mô hình sử dụng kỹ thuật Học chuyển giao (Transfer Learning) khởi tạo từ trọng số tiền huấn luyện COCO (yolo11n.pt) "
        "và tinh chỉnh toàn bộ mạng trên 2 lớp mục tiêu."
    )
    _add_body(
        doc,
        "Trong quá trình huấn luyện, tập dữ liệu được tăng cường trực tuyến (online data augmentation) gồm: "
        "Mosaic augmentation (ghép 4 ảnh giúp mô hình học tốt đối tượng nhỏ và nhiều người), biến đổi không gian màu HSV "
        "(tăng khả năng chống chịu thay đổi ánh sáng), dịch chuyển/tỷ lệ ngẫu nhiên và lật ngang (horizontal flip). "
        "Cơ chế dừng sớm (Early Stopping với patience = 20) và Mixed Precision (AMP) được bật để vừa tiết kiệm VRAM "
        "vừa tự động lưu lại checkpoint tốt nhất (best.pt) theo độ đo trên tập Validation."
    )

    train_min = round(tr["train_time_sec"] / 60.0, 2)
    bvm = tr.get("best_val_metrics", {})
    _add_styled_table(
        doc,
        ["Tham số / Cấu hình", "Giá trị sử dụng"],
        [
            ["Mô hình khởi tạo", str(tr["model_name"])],
            ["Phần cứng huấn luyện", f"{tr['gpu_name']} ({tr['device']})"],
            ["Kích thước ảnh đầu vào (imgsz)", f"{tr['imgsz']} × {tr['imgsz']}"],
            ["Batch size / Workers", f"batch = {tr['batch']}, workers = {tr['workers']}, AMP = {tr['amp']}"],
            ["Số epoch cấu hình / thực chạy", f"{tr['epochs_configured']} / {tr['epochs_completed']} (patience = {tr['patience']})"],
            ["Seed cố định", str(tr["seed"])],
            ["Tổng thời gian huấn luyện", f"{tr['train_time_sec']} giây (~{train_min} phút)"],
            ["Best Val mAP@0.5 / mAP@0.5:0.95", f"{bvm.get('map50', 0):.4f} / {bvm.get('map50_95', 0):.4f} (tại epoch {bvm.get('best_epoch', '-')})"],
        ],
        caption="Bảng 4: Cấu hình siêu tham số và thông số huấn luyện thực tế.",
    )
    _add_figure(doc, Path("artifacts/eval/training_curves.png"), "Hình 4: Diễn biến hàm mất mát (box, cls, dfl) và các chỉ số Precision, Recall, mAP qua các epoch.")

    # 5. Kết quả đánh giá
    doc.add_heading("5. Kết quả đánh giá", level=1)
    ov = ev["overall"]
    pc = ev["per_class"]
    spd = ev["speed"]
    _add_body(
        doc,
        f"Mô hình tốt nhất (best.pt) được đánh giá độc lập trên toàn bộ {ev['num_test_images']} ảnh của tập Test "
        "(hoàn toàn không tham gia quá trình huấn luyện hay chọn siêu tham số). Kết quả tổng thể đạt "
        f"Precision = {ov['precision']:.4f}, Recall = {ov['recall']:.4f}, F1-score = {ov['f1']:.4f}, "
        f"mAP@0.5 = {ov['map50']:.4f} và mAP@0.5:0.95 = {ov['map50_95']:.4f}. Tốc độ suy luận trung bình đạt "
        f"{spd['val_inference_ms']:.2f} ms/ảnh (tổng thời gian xử lý {spd['val_total_ms']:.2f} ms/ảnh, tương đương ~{spd['fps']} FPS "
        f"trên {tr['gpu_name']}), hoàn toàn đáp ứng nhu cầu tương tác tức thời trong ứng dụng prototype."
    )

    _add_styled_table(
        doc,
        ["Lớp đối tượng", "Precision", "Recall", "F1-score", "mAP@0.5", "mAP@0.5:0.95"],
        [
            ["Tổng thể (All)", f"{ov['precision']:.4f}", f"{ov['recall']:.4f}", f"{ov['f1']:.4f}", f"{ov['map50']:.4f}", f"{ov['map50_95']:.4f}"],
            ["with_mask", f"{pc['with_mask']['precision']:.4f}", f"{pc['with_mask']['recall']:.4f}", f"{pc['with_mask']['f1']:.4f}",
             f"{pc['with_mask']['map50']:.4f}", f"{pc['with_mask']['map50_95']:.4f}"],
            ["without_mask", f"{pc['without_mask']['precision']:.4f}", f"{pc['without_mask']['recall']:.4f}", f"{pc['without_mask']['f1']:.4f}",
             f"{pc['without_mask']['map50']:.4f}", f"{pc['without_mask']['map50_95']:.4f}"],
        ],
        caption="Bảng 5: Kết quả đánh giá định lượng trên tập Test độc lập (125 ảnh).",
    )

    _add_figure(doc, Path("artifacts/eval/confusion_matrix.png"), "Hình 5: Ma trận nhầm lẫn (Confusion Matrix) trên tập Test.", width_inches=4.9)
    _add_figure(doc, Path("artifacts/eval/pr_curve.png"), "Hình 6: Đường cong Precision-Recall (PR Curve) trên tập Test.", width_inches=5.0)
    _add_figure(doc, Path("artifacts/eval/f1_curve.png"), "Hình 7: Đường cong F1-Confidence trên tập Test.", width_inches=5.0)

    # 6. Hình minh họa dự đoán
    doc.add_heading("6. Hình minh họa dự đoán", level=1)
    _add_body(
        doc,
        "Để đánh giá trực quan năng lực tổng quát hóa của mô hình, các kết quả dự đoán được chia thành bốn nhóm minh họa: "
        "(1) các ảnh dự đoán chính xác tiêu biểu trên tập Test, (2) các ảnh đông người với nhiều khuôn mặt nhỏ, "
        "(3) các ca dự đoán còn sai sót (so sánh trực tiếp Ground Truth ở bên trái và Dự đoán ở bên phải), và "
        "(4) kết quả chạy thử nghiệm pipeline dự đoán trên bộ ảnh mới "
        f"(chế độ nguồn: {new_pred['source_mode']}, {new_pred['num_images']} ảnh, trung bình {new_pred['avg_latency_ms']} ms/ảnh)."
    )
    _add_figure(doc, Path("artifacts/eval/grid_success.png"), "Hình 8: Minh họa các ảnh dự đoán chính xác trên tập Test (xanh lá: with_mask, đỏ: without_mask).")
    _add_figure(doc, Path("artifacts/eval/grid_crowded.png"), "Hình 9: Minh họa khả năng phát hiện trên các ảnh đông người, nhiều khuôn mặt nhỏ.")
    _add_figure(doc, Path("artifacts/eval/grid_errors.png"), "Hình 10: So sánh Ground Truth (trái) và Dự đoán (phải) trên các ca phát sinh lỗi FP/FN điển hình.")
    _add_figure(doc, Path("artifacts/new_images/grid_new_images.png"), "Hình 11: Kết quả thử nghiệm chạy script dự đoán độc lập (predict_new.py) trên ảnh chưa thấy.")

    doc.add_heading("6.1. Ứng dụng Prototype Web (Streamlit)", level=2)
    _add_body(
        doc,
        "Đáp ứng mục Option nâng cao của đề bài, một ứng dụng web prototype đã được xây dựng trong tệp app.py bằng Streamlit. "
        "Người dùng có thể tải lên bất kỳ ảnh tĩnh nào (.jpg, .png, .webp) hoặc chọn nhanh ảnh mẫu từ tập Test, "
        "điều chỉnh trực tiếp hai thanh trượt Confidence threshold (mặc định 0.25) và NMS IoU threshold (mặc định 0.45), "
        "xem ảnh gốc song song ảnh đã vẽ khung bao xanh/đỏ, theo dõi số lượng người đeo/không đeo khẩu trang, "
        "thời gian xử lý (ms) và bảng chi tiết tọa độ cùng độ tin cậy của từng đối tượng phát hiện."
    )
    demo_screenshot = Path("artifacts/demo/streamlit_demo.png")
    if demo_screenshot.exists() and demo_screenshot.stat().st_size > 0:
        _add_figure(
            doc,
            demo_screenshot,
            "Hình 12: Giao diện chạy thực tế của ứng dụng prototype Streamlit (app.py) khi tải ảnh lên và dò tìm.",
            width_inches=6.0,
        )

    # 7. Nhận xét & hạn chế
    doc.add_heading("7. Nhận xét & hạn chế", level=1)
    e_wm = err["per_class_counts"]["with_mask"]
    e_wo = err["per_class_counts"]["without_mask"]
    _add_body(
        doc,
        f"Phân tích lỗi chi tiết ở ngưỡng conf = {err['conf_threshold']}, IoU = {err['iou_threshold']} trên {ev['num_test_images']} "
        f"ảnh Test cho thấy {err['zero_error_images']} ảnh đạt dự đoán hoàn hảo (0 lỗi) và {err['images_with_errors']} ảnh "
        f"còn phát sinh lỗi. Cụ thể: lớp with_mask đạt TP={e_wm['tp']}, FP={e_wm['fp']}, FN={e_wm['fn']}; "
        f"lớp without_mask đạt TP={e_wo['tp']}, FP={e_wo['fp']}, FN={e_wo['fn']}. "
        "Từ kết quả định lượng và kiểm tra trực quan các ca lỗi, rút ra những hạn chế chính sau:"
    )
    _add_bullet(
        doc,
        "Mất cân bằng lớp mạnh (4.51:1): ",
        "Số lượng mẫu without_mask ít hơn đáng kể so với with_mask khiến hiệu năng (đặc biệt là Recall và mAP) "
        "trên lớp without_mask thường thấp hơn và nhạy cảm hơn với ngưỡng tin cậy."
    )
    _add_bullet(
        doc,
        "Đối tượng rất nhỏ và cảnh đám đông dày đặc: ",
        f"Với {ds['bbox_area_summary']['small_boxes_pct_lt_1pct_area']}% khung bao có diện tích <1% ảnh (và có ảnh chứa "
        f"tới {ds['faces_per_image']['max']} khuôn mặt), các khuôn mặt ở xa hậu cảnh, bị mờ hoặc che khuất một phần "
        "là nguyên nhân chính gây bỏ sót (False Negative)."
    )
    _add_bullet(
        doc,
        "Nhiễu nền (background noise) từ 76 ảnh hỗn hợp: ",
        "Do yêu cầu giữ 2 lớp thuần túy và không bỏ mất 22% mẫu without_mask, 76 ảnh chứa đồng thời nhãn hợp lệ và "
        "nhãn mask_weared_incorrect đã được bỏ riêng box đeo sai. Những khuôn mặt đeo lệch này trở thành vùng nền không có nhãn "
        "khi huấn luyện, có thể tạo ra một số ca False Positive nhỏ khi mô hình gặp người đeo khẩu trang hở mũi/cằm."
    )
    _add_bullet(
        doc,
        "Phạm vi thử nghiệm một họ kiến trúc và dữ liệu quy mô vừa: ",
        "Tập dữ liệu 832 ảnh còn tương đối nhỏ nên khả năng tổng quát hóa với khẩu trang họa tiết lạ, kính râm, râu rậm "
        "hoặc điều kiện ban đêm/ngược sáng vẫn cần thêm dữ liệu thực tế đa dạng."
    )

    # 8. Đề xuất cải thiện
    doc.add_heading("8. Đề xuất cải thiện", level=1)
    _add_bullet(
        doc,
        "Xử lý mất cân bằng dữ liệu cho lớp without_mask: ",
        "Áp dụng tăng cường dữ liệu có trọng số (oversampling các ảnh chứa without_mask hoặc kỹ thuật Copy-Paste augmentation) "
        "và bổ sung thêm ảnh khuôn mặt không đeo khẩu trang từ các nguồn công khai (như WIDER FACE) để cân bằng tỷ lệ hai lớp."
    )
    _add_bullet(
        doc,
        "Nâng cao khả năng bắt khuôn mặt nhỏ: ",
        "Tăng độ phân giải đầu vào lên imgsz=800 hoặc 960, thử nghiệm kiến trúc lớn hơn như YOLO11s/YOLO11m (khi có GPU VRAM >= 8GB) "
        "hoặc áp dụng kỹ thuật cắt lát suy luận SAHI (Slicing Aided Hyper Inference) cho các ảnh đám đông mật độ cao."
    )
    _add_bullet(
        doc,
        "Mở rộng thành bài toán 3 lớp và chuẩn hóa nhãn: ",
        "Thu thập bổ sung dữ liệu cho lớp mask_weared_incorrect (đeo khẩu trang sai cách — hở mũi/kéo dưới cằm) để hệ thống "
        "vừa hết nhiễu nền vừa đáp ứng tốt hơn nhu cầu giám sát y tế thực tế."
    )
    _add_bullet(
        doc,
        "Tối ưu triển khai thực tế: ",
        "Xuất mô hình sang định dạng ONNX hoặc TensorRT (FP16/INT8) để tăng tốc độ suy luận, mở rộng ứng dụng Streamlit "
        "hỗ trợ nhận diện theo luồng video/webcam thời gian thực và ghi log thống kê cảnh báo."
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path


if __name__ == "__main__":
    report_file = generate_report()
    print(f"Generated report successfully: {report_file}")
