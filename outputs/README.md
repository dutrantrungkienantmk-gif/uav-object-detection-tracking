# Outputs Directory

> **Trạng thái hiện tại:** Dự án đang ở giai đoạn thiết lập dữ liệu & bộ nhãn — **chưa chạy huấn luyện hay kiểm thử mô hình** trên `visdrone_custom.mp4`, nên chưa có kết quả suy luận trong thư mục này.

Khi bước đánh giá hoặc huấn luyện được thực hiện sau này, kết quả sẽ được gom gọn theo từng lượt chạy:

- **`outputs/<run_tag>/`** (đánh giá Detection / Tracking):
  - `summary.json`: bảng tổng hợp chỉ số (`mAP@50`, `F1`, `TP/FP/FN`, `Small-Object Recall`, `HOTA`, `IDF1`, `IDSW`, `FPS`).
  - `per_frame.csv`: chỉ số chi tiết theo từng khung hình.
  - `preds.json`: dự đoán thô (`conf ≥ 0.001`) để tái đánh giá nhiều ngưỡng mà không cần chạy lại suy luận.
  - `error_cases/`: các khung hình lỗi nặng nhất phục vụ phân tích lỗi.
  - `demo.mp4`: video trực quan hóa H.264 *(chỉ lưu cục bộ, không đẩy lên GitHub)*.
- **`outputs/train/`**: log và biểu đồ huấn luyện khi thực hiện bước training.
