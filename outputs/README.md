# Outputs Directory

Mỗi lần chạy đánh giá bằng `tools/run_baseline_diagnostic.py` lưu trọn bộ kết quả trong một thư mục riêng `outputs/<run_tag>/`:

- `summary.json`: bảng tổng hợp chỉ số toàn chuỗi (`mAP@50`, `F1`, `TP/FP/FN`, `Small-Object Recall`, `FPS`).
- `per_frame.csv`: chỉ số chi tiết từng khung hình.
- `preds.json`: dự đoán thô (`conf ≥ 0.001`) để tái đánh giá nhiều ngưỡng mà không cần chạy lại suy luận.
- `error_cases/`: top khung hình lỗi nặng nhất (`FP + FN` lớn nhất).
- `demo.mp4`: video H.264 trực quan hóa GT + YOLO + IoU *(chỉ lưu cục bộ do vượt giới hạn `100 MB` của GitHub)*.
