# Thư mục Kết quả (`outputs/`)

Chứa log huấn luyện, kết quả đánh giá định lượng (`summary.json`, `summary.md`, `per_frame.csv`) và ảnh/video minh họa theo từng giai đoạn.

## Các thư mục hiện có

- **`outputs/train/`** *(log, `results.csv`, ảnh batch và trọng số `best.pt` đã đẩy lên Git; bỏ qua `last.pt`)*:
  - `train/v1/`: Vòng 1 (Epoch `7/22`, `292` ảnh).
  - `train/v2_tuned/`: Vòng 2 chống overfit (Epoch `18/43`, `292` ảnh).
  - `train/v3_al508/`: Vòng 3 Active Learning từ `508` ảnh (Epoch `7/32`, `418` ảnh train + `66` `ignore`).
- **Video demo trên `visdrone_custom.mp4`** *(gói `.zip` lưu trên Release [`v0.3-videos`](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/tag/v0.3-videos) vì `> 100 MB`)*:
  - `outputs/yolo11m_visdrone_det_img1280_visdrone_custom/`: Baseline Tuần 1 ([demo_baseline_week1.zip](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/download/v0.3-videos/demo_baseline_week1.zip), `191,818` box, `37.3 FPS_det`).
  - `outputs/test/v1_demo/`: Vòng 1 ([demo_train_v1.zip](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/download/v0.3-videos/demo_train_v1.zip), `364,558` box, `boat: 75,166`, `39.1 FPS_det`).
  - `outputs/test/v2_demo/`: Vòng 2 ([demo_train_v2.zip](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/download/v0.3-videos/demo_train_v2.zip), `330,624` box, `boat: 75,618`, `35.1 FPS_det`).
  - `outputs/test/v3_demo/`: Vòng 3 ([demo_train_v3.zip](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/download/v0.3-videos/demo_train_v3.zip), `412,250` box, `boat: 81,916`, `41.8 FPS_det`).
- **`outputs/test/16_Video34s/`** *(chạy thử trên video độc lập `data/raw/custom_videos/test/16_Video34s.mp4`, không train trên video này)*:
  - `16_Video34s_v3_demo.mp4` ([demo_test_16_Video34s_v3.zip](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/download/v0.3-videos/demo_test_16_Video34s_v3.zip), `v3_al508`, `conf=0.35`, `1,020` frame = `34s`, `9,201` box: `boat 8,146`, `car 679`, `0` báo giả mái nhà, `17.4 FPS_det`).
- **`outputs/eval/`** *(chấm điểm định lượng 6 lớp)*:
  - `eval/baseline_visdrone/summary.json` (`mAP@50 = 0.3922`, `F1 = 0.4130`, `boat = 0.0000`).
  - `eval/baseline_coco/summary.json` (`mAP@50 = 0.2659`, `F1 = 0.2801`, `boat = 0.4030`, `SmallRec = 6.38%`).
  - `eval/v1_val60/summary.json`: Vòng 1 trên `60` ảnh chuẩn (`mAP@50 = 0.8059`, `F1 = 0.7217`, `boat = 0.8659`).
  - `eval/v2_val60/summary.json` & `eval/v2_pier15/summary.json`: Vòng 2 trên `60` ảnh (`F1 = 0.7480`) và `15` ảnh cuối cầu cảng (`boat AP@50 = 0.3328`).
  - `eval/v3_val60/summary.json` & `eval/v3_val60_conf035/summary.json`: Vòng 3 trên `60` ảnh (`mAP@50 = 0.8171`, `bicycle = 0.7143`).
  - `eval/v3_pier15/summary.json` & `eval/v3_pier15_conf035/summary.json`: Vòng 3 trên `15` ảnh cuối cầu cảng (`F1 = 0.8344`, `boat AP@50 = 0.8063`).
  - `eval/v3_val75/summary.json`: Vòng 3 trên đủ `75` ảnh (`conf = 0.25`).
  - **`eval/v3_gt_vs_pred_val75/`**: `75` ảnh đối chiếu `GT vs Dự đoán` (`gt_vs_pred/`), báo cáo có chú thích ([summary.md](eval/v3_gt_vs_pred_val75/summary.md)), `per_frame.csv` và `summary.json` (`Mean IoU = 77.09%`, lệch tâm trung vị `2.45 px`).
  - Bảng so sánh chi tiết xem tại [docs/report/Detection/baseline_and_v1_custom.md](../docs/report/Detection/baseline_and_v1_custom.md).
- **`outputs/gt_preview/`**: ảnh xem trước hộp bao GT mẫu (`frame_0001_gt.jpg`, Tuần 2).

## Lệnh chạy thử trên một video mới

```powershell
cd d:\object_dectection_tracking; python tools/run_video_inference.py --video "<duong_dan_video.mp4>" --weights "outputs/train/v3_al508/weights/best.pt" --run-label "v3_test" --output-dir "outputs/test/<ten_video>" --imgsz 1280 --conf 0.35 --half --save-video --video-name "<ten_video>_v3_demo.mp4" --sample-interval-sec 10
```

*(Thêm `--max-frames 300` để test nhanh 10 giây đầu, hoặc `--tracker botsort.yaml` để bật giữ `#ID`.)*

## Quy ước lưu kết quả đánh giá

Mỗi thư mục trong `outputs/eval/<ten_luot_chay>/` gồm:
- `summary.json` (và `summary.md` nếu xuất bản đọc nhanh): tổng hợp `mAP@50`, `P/R/F1`, `TP/FP/FN`, `SmallRec`, `FPS`.
- `per_frame.csv`: số liệu từng khung hình.
- `gt_vs_pred/` hoặc `error_cases/`: ảnh đối chiếu lỗi trực quan.
- Các trọng số `best.pt` đẩy trực tiếp trên Git (`last.pt` bỏ qua); video demo `> 100 MB` đóng gói `.zip` tại Release [`v0.3-videos`](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/tag/v0.3-videos).
