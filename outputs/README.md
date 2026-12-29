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
- **`outputs/eval/`** *(Chấm điểm định lượng 6 lớp trên `bootstrap_v1_val` `60` ảnh & `pier_end_holdout15` `15` ảnh cuối cầu cảng)*:
  - `baseline_yolo11m_visdrone_bootstrap_v1_val/summary.json`: mốc Baseline 1 (`mAP@50 = 0.3922`, `F1 = 0.4130`, `boat = 0.0000`).
  - `baseline_yolo11s_coco_bootstrap_v1_val/summary.json`: mốc Baseline 2 (`mAP@50 = 0.2659`, `F1 = 0.2801`, `boat = 0.4030`, `SmallRec = 6.38%`).
  - `yolo11m_visdrone_custom_v1_bootstrap_v1_val/summary.json`: Fine-tune `v1` (`mAP@50 = 0.8059`, `F1 = 0.7217`, `boat = 0.8659`, `SmallRec = 56.99%`).
  - `yolo11m_visdrone_custom_v2_tuned_bootstrap_v1_val/summary.json`: Fine-tune `v2_tuned` (`F1 = 0.7480`, `P = 0.8049`, `R = 0.6986`, `boat = 0.8842`, `motorbike = 0.7711`, `FP -19%`).
  - `v2_tuned_on_pier_end_holdout15/summary.json`: đối chứng `v2_tuned` trên `15` ảnh cuối cầu cảng (`F1 = 0.7216`, `boat AP@50 = 0.3328`, `boat Recall = 27.1%`).
  - `v3_al508_bootstrap_v1_val/summary.json`: Fine-tune `v3_al508` trên `60` ảnh chuẩn (`mAP@50 = 0.8171` — kỷ lục mới, `R = 0.7083`, `SmallRec = 57.68%`, `bicycle AP@50 = 0.7143`, `FPS_det = 44.2`).
  - `v3_al508_on_pier_end_holdout15/summary.json`: Fine-tune `v3_al508` trên `15` ảnh cuối cầu cảng (`F1 = 0.8344` `+11.28%`, `boat AP@50 = 0.8063` `+47.35%`, `boat Recall = 77.1%` `+50.0%`, `SmallRec = 72.64%`).
  - `v3_al508_bootstrap_v3_val/summary.json`: tổng hợp `75` ảnh val của Vòng 3 (`mAP@50 = 0.7998`, `F1 = 0.7294`, `SmallRec = 59.02%`).
  - Xem báo cáo phân tích đầy đủ tại [docs/report/Detection/baseline_and_v1_custom.md](../docs/report/Detection/baseline_and_v1_custom.md).
- **`outputs/yolo11m_v2_tuned_det_img1280_visdrone_custom/`** *(Video kiểm thử Vòng 2 — `train_v2_demo.mp4`)*:
  - Suy luận `v2_tuned/weights/best.pt` trên toàn bộ `visdrone_custom.mp4` (`330,624` box, `boat: 75,618`, `FPS_det = 35.1`, `FPS_e2e = 21.6`).
- **`outputs/yolo11m_visdrone_custom_v3_al508_img1280_det_img1280_visdrone_custom/`** *(Video kiểm thử Vòng 3 — `train_v3_demo.mp4`)*:
  - Suy luận `v3_al508/weights/best.pt` trên toàn bộ `visdrone_custom.mp4` (`412,250` box, `boat: 81,916`, `FPS_det = 41.8`, `FPS_e2e = 26.6`, khắc phục thiếu thuyền sát cầu cảng & loại bỏ báo giả xe lu đỏ).
- **`outputs/v3_test_det_img1280_Video1/`** *(Kiểm thử suy luận trên video độc lập mới `Video1.mp4`, không train trên video này)*:
  - Chạy `v3_al508/weights/best.pt` (`imgsz=1280`, `conf=0.35`, `FP16`) trên `Video1.mp4` (`1,020` frame = `34s`, `9,201` box: `boat 8,146`, `car 679`, `motorbike 282`, `person 67`, `truck 21`, `bicycle 6`, `0` báo giả trên khu mái nhà, `FPS_det = 17.4`, xuất `Video1_v3_demo.mp4`).
- **`outputs/train/`** *(Các vòng huấn luyện YOLO11m 6 lớp)*:
  - `yolo11m_visdrone_custom_v1_img1280/`: Vòng 1 (`weights/best.pt`, Epoch 7, `results.csv`, biểu đồ).
  - `yolo11m_visdrone_custom_v2_tuned_img1280/`: Vòng 2 chống overfit (`weights/best.pt`, Epoch 18, `results.csv`, biểu đồ).
  - `yolo11m_visdrone_custom_v3_al508_img1280/`: Vòng 3 Active Learning `508` khung hình (`weights/best.pt`, Epoch 7 / 32, `results.csv`, biểu đồ).

## Lệnh nhanh chạy kiểm thử một video bất kỳ

```powershell
cd d:\object_dectection_tracking; python tools/run_video_inference.py --video "<duong_dan_video.mp4>" --weights "outputs/train/yolo11m_visdrone_custom_v3_al508_img1280/weights/best.pt" --run-label "v3_test" --imgsz 1280 --conf 0.35 --half --save-video --video-name "<ten_video_ket_qua.mp4>" --sample-interval-sec 10
```

*(Thêm `--max-frames 300` để test nhanh 10 giây đầu, hoặc `--tracker botsort.yaml` để bật theo vết giữ `#ID`.)*

## Quy ước lưu trữ cho các lượt đánh giá & huấn luyện tiếp theo

- **`outputs/<run_tag>/`** (đánh giá Detection / Tracking có Ground Truth):
  - `summary.json`: bảng tổng hợp chỉ số (`mAP@50`, `F1`, `TP/FP/FN`, `Small-Object Recall`, `HOTA`, `IDF1`, `IDSW`, `FPS`).
  - `per_frame.csv`: chỉ số chi tiết theo từng khung hình.
  - `preds.json`: dự đoán thô (`conf ≥ 0.001`) để tái đánh giá nhiều ngưỡng mà không cần chạy lại suy luận.
  - `error_cases/`: các khung hình lỗi nặng nhất phục vụ phân tích lỗi.
  - `demo.mp4`: video trực quan hóa H.264 *(chỉ lưu cục bộ, không đẩy lên GitHub)*.
- **`outputs/train/`**: log và biểu đồ huấn luyện khi thực hiện bước training.
