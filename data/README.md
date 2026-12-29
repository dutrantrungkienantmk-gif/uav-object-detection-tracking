# Data Directory

Cấu trúc dữ liệu áp dụng nguyên tắc **chia tập ở mức video (Video-Level Split — chống Data Leakage tuyệt đối)**: toàn bộ khung hình của cùng một chuyến bay/bối cảnh chỉ nằm trong **1 phân tập duy nhất** (`train`, `val` hoặc `test`), tuyệt đối không dùng chung video giữa Train và Val/Test cuối cùng.

## 1. Cấu trúc thư mục

```text
data/
├── raw/custom_videos/
│   ├── train/
│   │   └── visdrone_custom.mp4    # Video nguồn Train (1920x1080, 30 FPS, 5,746 frame, 191.53s — không đẩy .mp4 lên Git)
│   ├── val/                       # Trống — đặt video UAV độc lập cho tập Validation tại đây
│   └── test/                      # Trống — đặt video UAV độc lập cho tập Test cuối cùng tại đây
└── processed/visdrone_custom/     # Lưu cục bộ (bỏ qua trên Git theo .gitignore)
    ├── train/                     # Đủ 508 ảnh + 508 nhãn YOLO (.txt) + 66 ignore + MOT gt.txt từ visdrone_custom.mp4
    ├── val/                       # Trống (images/, labels/, gt/) — chờ trích khung & gán nhãn video Val độc lập
    ├── test/                      # Trống (images/, labels/, gt/) — chờ trích khung & gán nhãn video Test độc lập
    └── train_splits/              # Các file chia holdout nội bộ (bootstrap_v1..v3) phục vụ so sánh hội tụ trong train
```

## 2. Bộ nhãn & lệnh trích khung cho video `val` / `test` mới

- **Bộ 6 nhãn chính + `ignore`:** `0: person`, `1: boat`, `2: motorbike`, `3: bicycle`, `4: truck`, `5: car` (chi tiết tại [configs/visdrone_custom.yaml](../configs/visdrone_custom.yaml) và [labeling_guidelines_custom.md](../docs/report/Detection/labeling_guidelines_custom.md)).
- **Trích khung trực tiếp cho video mới đặt vào `val/` hoặc `test/`:**

```powershell
# Trích khung cho video Validation độc lập -> data/processed/visdrone_custom/val/images/
python tools/extract_custom_frames.py --video data/raw/custom_videos/val/<ten_video_val>.mp4 --split val --stride 10

# Trích khung cho video Test độc lập -> data/processed/visdrone_custom/test/images/
python tools/extract_custom_frames.py --video data/raw/custom_videos/test/<ten_video_test>.mp4 --split test --stride 10
```
