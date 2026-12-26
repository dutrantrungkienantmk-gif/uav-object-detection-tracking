# Outputs Directory

Thư mục này lưu trữ kết quả thực nghiệm (suy luận baseline, chẩn đoán lỗi, đánh giá mô hình và huấn luyện) gom gọn theo từng lượt chạy (`<run_tag>`).

## Các lượt chạy hiện có

- **`outputs/yolo11m_visdrone_det_img1280_visdrone_custom/`** *(Tuần 1 — chạy thử baseline Object Detection pretrained)*:
  - Chạy `yolo11m_visdrone` (`weights/pretrained/yolo11m_visdrone.pt`, `imgsz=1280`, `conf=0.25`, `FP16`) trên toàn bộ `visdrone_custom.mp4` (`5,746` frame, `1920×1080`, `30 FPS`).
  - `summary.json`: bảng thống kê tổng hợp (`191,818` box, `60.95%` vật thể nhỏ `<32×32 px`, `FPS_det = 37.3`, `FPS_e2e = 22.2`).
  - `per_frame.csv`: thống kê phát hiện và tốc độ xử lý chi tiết cho từng khung hình.
  - `samples/`: 17 ảnh chụp mẫu tiêu biểu (bao gồm `peak_f5042_t168s_n110.jpg`).
  - `demo.mp4`: video trực quan hóa H.264 *(lưu cục bộ, không đẩy lên Git do quy tắc `*.mp4` trong `.gitignore`)*.
  - Xem phân tích chi tiết tại [docs/report/week_1_report.md](../docs/report/week_1_report.md).
- **`outputs/gt_preview/`** *(Tuần 2 — kiểm thử trực quan nhãn mẫu CVAT)*:
  - Chứa ảnh xem trước hộp bao Ground Truth (`frame_0001_gt.jpg`) phục vụ kiểm tra nhanh quy ước 6 lớp (xem [docs/report/week_2_report.md](../docs/report/week_2_report.md)).

## Quy ước lưu trữ cho các lượt đánh giá & huấn luyện tiếp theo

- **`outputs/<run_tag>/`** (đánh giá Detection / Tracking có Ground Truth):
  - `summary.json`: bảng tổng hợp chỉ số (`mAP@50`, `F1`, `TP/FP/FN`, `Small-Object Recall`, `HOTA`, `IDF1`, `IDSW`, `FPS`).
  - `per_frame.csv`: chỉ số chi tiết theo từng khung hình.
  - `preds.json`: dự đoán thô (`conf ≥ 0.001`) để tái đánh giá nhiều ngưỡng mà không cần chạy lại suy luận.
  - `error_cases/`: các khung hình lỗi nặng nhất phục vụ phân tích lỗi.
  - `demo.mp4`: video trực quan hóa H.264 *(chỉ lưu cục bộ, không đẩy lên GitHub)*.
- **`outputs/train/`**: log và biểu đồ huấn luyện khi thực hiện bước training.
