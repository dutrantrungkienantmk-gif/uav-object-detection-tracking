# Thư mục Kết quả (`outputs/`)

Chứa video kết quả suy luận theo từng phân tập (`demo/`, `train/`, `val/`, `test/`), bảng chấm điểm định lượng (`eval/`) và ảnh kiểm tra GT (`gt_preview/`). *(Trọng số, `args.yaml`, `results.csv` và biểu đồ của 3 vòng train nằm tại [weights/finetuned/](../weights/README.md).)*

## Các thư mục hiện có

- **`outputs/demo/`** *(chạy thử mô hình gốc chưa fine-tune)*:
  - `demo/baseline_demo/`: Baseline Tuần 1 dùng `yolo11m_visdrone.pt` ([demo_baseline_week1.zip](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/download/v0.3-videos/demo_baseline_week1.zip), `191,818` box, `37.3 FPS_det`).
- **`outputs/train/`** *(chỉ giữ video demo các vòng đã fine-tune chạy trên `data/raw/custom_videos/train/visdrone_custom.mp4`; file `.mp4` `> 100 MB` lưu `.zip` trên Release [`v0.3-videos`](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/tag/v0.3-videos))*:
  - `train/v1_demo/`: Vòng 1 ([demo_train_v1.zip](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/download/v0.3-videos/demo_train_v1.zip), `364,558` box, `boat: 75,166`, `39.1 FPS_det`).
  - `train/v2_demo/`: Vòng 2 ([demo_train_v2.zip](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/download/v0.3-videos/demo_train_v2.zip), `330,624` box, `boat: 75,618`, `35.1 FPS_det`).
  - `train/v3_demo/`: Vòng 3 ([demo_train_v3.zip](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/download/v0.3-videos/demo_train_v3.zip), `412,250` box, `boat: 81,916`, `41.8 FPS_det`).
- **`outputs/val/`** *(kết quả chạy trên các video độc lập trong `data/raw/custom_videos/val/`)*:
  - `val/06_Video15s/`: `06_Video15s_v3_demo.mp4` ([demo_val_06_Video15s_v3.zip](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/download/v0.3-videos/demo_val_06_Video15s_v3.zip), `v3_al508`, `conf=0.35`, `903` frame = `15.1s`, `32,381` box: `boat 28,671`, `truck 1,300`, `42.1 FPS_det`).
- **`outputs/test/`** *(kết quả chạy trên các video độc lập trong `data/raw/custom_videos/test/`)*:
  - `test/16_Video34s/`: `16_Video34s_v3_demo.mp4` ([demo_test_16_Video34s_v3.zip](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/download/v0.3-videos/demo_test_16_Video34s_v3.zip), `v3_al508`, `conf=0.35`, `1,020` frame = `34s`, `9,201` box: `boat 8,146`, `car 679`, `0` báo giả mái nhà, `17.4 FPS_det`).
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
cd d:\object_dectection_tracking; python tools/run_video_inference.py --video "<duong_dan_video.mp4>" --weights "weights/finetuned/v3_al508/weights/best.pt" --run-label "v3_test" --output-dir "outputs/test/<ten_video>" --imgsz 1280 --conf 0.35 --half --save-video --video-name "<ten_video>_v3_demo.mp4" --sample-interval-sec 10
```

*(Thêm `--max-frames 300` để test nhanh 10 giây đầu, hoặc `--tracker botsort.yaml` để bật giữ `#ID`.)*

## Quy ước lưu kết quả đánh giá

Mỗi thư mục trong `outputs/eval/<ten_luot_chay>/` gồm:
- `summary.json` (và `summary.md` nếu xuất bản đọc nhanh): tổng hợp `mAP@50`, `P/R/F1`, `TP/FP/FN`, `SmallRec`, `FPS`.
- `per_frame.csv`: số liệu từng khung hình.
- `gt_vs_pred/` hoặc `error_cases/`: ảnh đối chiếu lỗi trực quan.
- Các trọng số `best.pt` đẩy trực tiếp tại `weights/finetuned/` (`last.pt` bỏ qua); video demo `> 100 MB` đóng gói `.zip` tại Release [`v0.3-videos`](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/tag/v0.3-videos).
