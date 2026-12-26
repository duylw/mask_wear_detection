Thư mục này dùng để chứa các ảnh thực tế ngoài dataset để thử nghiệm mô hình (Mục 3 của lab_des.txt).

Cách dùng:
1. Bỏ thêm ảnh định dạng .jpg, .jpeg, .png hoặc .webp vào thư mục này.
2. Chạy lệnh:
   uv run python src/predict_new.py --source test_new_images

Nếu thư mục này chưa có file ảnh nào, script sẽ tự động chọn 6 ảnh tiêu biểu từ tập Test độc lập (chưa từng thấy khi train/val) để tạo ảnh minh họa dự đoán.
