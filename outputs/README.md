# Outputs Directory

Thư mục này lưu trữ kết quả thực nghiệm (suy luận baseline, chẩn đoán lỗi, đánh giá mô hình và huấn luyện) gom gọn theo từng lượt chạy (`<run_tag>`).

## Các lượt chạy hiện có (đã chuẩn hóa tên ngắn gọn theo giai đoạn)

- **`outputs/train/`** *(Trọng số, `results.csv` và biểu đồ của 3 vòng huấn luyện YOLO11m 6 lớp)*:
  - `train/v1/`: Vòng 1 (`weights/best.pt`, Epoch 7 / 22, `292` ảnh).
  - `train/v2_tuned/`: Vòng 2 chống overfit (`weights/best.pt`, Epoch 18 / 43, `292` ảnh).
  - `train/v3_al508/`: Vòng 3 Active Learning `508` khung hình (`weights/best.pt`, Epoch 7 / 32, `418` ảnh train + `66` vùng `ignore`).
- **Video demo trực quan hóa theo từng giai đoạn trên `visdrone_custom.mp4`** *(file `.mp4` lưu cục bộ, không đẩy Git)*:
  - **`outputs/v1_demo/`** → `train_v1_demo.mp4` (`train/v1/weights/best.pt`, `364,558` box, `boat: 75,166`, `FPS_det = 39.1`).
  - **`outputs/v2_demo/`** → `train_v2_demo.mp4` (`train/v2_tuned/weights/best.pt`, `330,624` box, `boat: 75,618`, `FPS_det = 35.1`).
  - **`outputs/v3_demo/`** → `train_v3_demo.mp4` (`train/v3_al508/weights/best.pt`, `412,250` box, `boat: 81,916`, `FPS_det = 41.8`, bắt đủ thuyền cuối bến & bỏ xe lu đỏ).
  - **`outputs/yolo11m_visdrone_det_img1280_visdrone_custom/`** *(Baseline Tuần 1 chưa fine-tune — giữ nguyên tên để không gãy liên kết báo cáo [week_1_report.md](../docs/report/week_1_report.md))*: `demo.mp4`, `191,818` box, `FPS_det = 37.3`.
- **`outputs/test_Video1/`** *(Kiểm thử suy luận trên video độc lập `Video1.mp4`, không train trên video này)*:
  - `Video1_v3_demo.mp4` (`train/v3_al508/weights/best.pt`, `conf=0.35`, `1,020` frame = `34s`, `9,201` box: `boat 8,146`, `car 679`, `0` báo giả mái nhà, `FPS_det = 17.4`).
- **`outputs/eval/`** *(Chấm điểm định lượng 6 lớp & bộ ảnh đối chiếu `GT vs Dự đoán`)*:
  - `eval/baseline_visdrone/summary.json` (`mAP@50 = 0.3922`, `F1 = 0.4130`, `boat = 0.0000`).
  - `eval/baseline_coco/summary.json` (`mAP@50 = 0.2659`, `F1 = 0.2801`, `boat = 0.4030`, `SmallRec = 6.38%`).
  - `eval/v1_val60/summary.json`: Vòng 1 trên `60` ảnh chuẩn (`mAP@50 = 0.8059`, `F1 = 0.7217`, `boat = 0.8659`).
  - `eval/v2_val60/summary.json` & `eval/v2_pier15/summary.json`: Vòng 2 trên `60` ảnh chuẩn (`F1 = 0.7480`, `P = 0.8049`) và `15` ảnh cuối cầu cảng (`boat AP@50 = 0.3328`).
  - `eval/v3_val60/summary.json` & `eval/v3_val60_conf035/summary.json`: Vòng 3 trên `60` ảnh chuẩn (`mAP@50 = 0.8171` — kỷ lục mới, `bicycle = 0.7143`).
  - `eval/v3_pier15/summary.json` & `eval/v3_pier15_conf035/summary.json`: Vòng 3 trên `15` ảnh cuối cầu cảng (`F1 = 0.8344`, `boat AP@50 = 0.8063`, `Recall = 77.1%`).
  - `eval/v3_val75/summary.json`: Vòng 3 tổng hợp `75` ảnh val (`conf = 0.25`).
  - **`eval/v3_gt_vs_pred_val75/`**: bộ **75 ảnh đối chiếu trực quan `GT vs Dự đoán`** (`gt_vs_pred/`), báo cáo tóm tắt có chú thích ([summary.md](eval/v3_gt_vs_pred_val75/summary.md)), `per_frame.csv` và `summary.json` có độ lệch pixel (`Mean IoU = 0.7709`, lệch tâm trung vị `2.45 px`, `BBox MAE = 3.46 px`).
  - Xem báo cáo phân tích đầy đủ tại [docs/report/Detection/baseline_and_v1_custom.md](../docs/report/Detection/baseline_and_v1_custom.md).
- **`outputs/gt_preview/`** *(Tuần 2 — ảnh xem trước hộp bao GT mẫu `frame_0001_gt.jpg`)*.

## Lệnh nhanh chạy kiểm thử một video bất kỳ

```powershell
cd d:\object_dectection_tracking; python tools/run_video_inference.py --video "<duong_dan_video.mp4>" --weights "outputs/train/v3_al508/weights/best.pt" --run-label "v3_test" --output-dir "outputs/test_<ten_video>" --imgsz 1280 --conf 0.35 --half --save-video --video-name "<ten_video>_v3_demo.mp4" --sample-interval-sec 10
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
