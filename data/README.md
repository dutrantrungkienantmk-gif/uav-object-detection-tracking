# Thư mục Dữ liệu (`data/`)

Dữ liệu được chia theo **mức video / địa điểm** để tránh rò rỉ dữ liệu (data leakage): tất cả khung hình của cùng một địa điểm hoặc chuyến bay chỉ nằm trong một tập duy nhất (`train`, `val` hoặc `test`). 5 cặp video quay trùng địa điểm (`01+17`, `03+10`, `04+07`, `05+06`, `16+18`) đều được giữ chung trong cùng một tập.

## 1. Phân bổ 19 video nguồn (`593.8s` - tỷ lệ `69.9% / 10.0% / 20.1%`)

*(Ảnh/nhãn `processed/` và `14/19` video `< 100 MB` nằm trực tiếp trên nhánh `feature/week_3`; `5` video `train/` vượt giới hạn `100 MB` của GitHub được đóng gói `.zip` tại Release [`v0.3-videos`](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/tag/v0.3-videos): [train_visdrone_custom.zip](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/download/v0.3-videos/train_visdrone_custom.zip) (`1.39 GB`) và [train_videos_08_09_12_17.zip](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/download/v0.3-videos/train_videos_08_09_12_17.zip) (`571 MB`) - giải nén tại thư mục gốc dự án là khớp đường dẫn.)*

| Tập | Video trong `data/raw/custom_videos/<split>/` | Số video | Thời lượng | Tỷ trọng | Trạng thái khung hình trong `processed/` |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`train/`** | `visdrone_custom.mp4` (`191.5s`, 1080p) + 10 video mở rộng: `01_Video07s`, `17_Video38s`, `03_Video10s`, `10_Video24s`, `08_Video18s`, `09_Video19s`, `11_Video24s`, `12_Video25s`, `13_Video29s`, `14_Video29s` | `11` | `415.4s` | `69.9%` | `508` ảnh đã có đủ nhãn GT (`33,354` box, `66` ignore) từ `visdrone_custom.mp4` |
| **`val/`** | `04_Video14s.mp4` (`13.8s`, 1440p), `07_Video16s.mp4` (`15.6s`, 1440p), `05_Video15s.mp4` (`14.7s`, 1080p), `06_Video15s.mp4` (`15.1s`, 1080p) | `4` | `59.2s` | `10.0%` | `81` ảnh đã trích và kiểm định trên CVAT (`Job #27..#30`: `8,205` box + `52` ignore), chờ rà lại rồi xuất `labels/` |
| **`test/`** | `02_Video10s.mp4` (`10.0s`, 1080p), `15_Video31s.mp4` (`31.2s`, 4K), `16_Video34s.mp4` (`34.0s`, 1080p), `18_Video44s.mp4` (`44.0s`, 1080p) | `4` | `119.2s` | `20.1%` | `151` ảnh đã trích (`20..49` ảnh/video), chưa gán nhãn - giữ riêng để chấm điểm cuối |
| **Tổng** | - | **`19`** | **`593.8s`** | **`100.0%`** | **`740` ảnh** (`68.6% / 10.9% / 20.4%`) |

## 2. Cấu trúc thư mục

```text
data/
├── raw/custom_videos/
│   ├── train/                     # 11 video train (415.4s)
│   ├── val/                       # 4 video validation độc lập (59.2s)
│   └── test/                      # 4 video test độc lập (119.2s)
└── processed/visdrone_custom/     # Đã đẩy lên Git (trừ thư mục cvat_backups/)
    ├── train/                     # 508 ảnh + 508 nhãn YOLO (.txt) + 66 ignore + MOT gt.txt
    ├── val/                       # 81 ảnh độc lập (images/, labels/, gt/)
    ├── test/                      # 151 ảnh độc lập (images/, labels/, gt/)
    └── train_splits/              # Các danh sách chia nội bộ (bootstrap_v1..v3) trong train
```

## 3. Bộ nhãn & lệnh trích khung

- **6 nhãn chính + `ignore`:** `0: person`, `1: boat`, `2: motorbike`, `3: bicycle`, `4: truck`, `5: car` (xem [configs/visdrone_custom.yaml](../configs/visdrone_custom.yaml) và [labeling_guidelines_custom.md](../docs/report/Detection/labeling_guidelines_custom.md)).
- **Trích khung từ video mới:**

```powershell
python tools/extract_custom_frames.py --video data/raw/custom_videos/val/<ten_video>.mp4 --split val --stride 45
python tools/extract_custom_frames.py --video data/raw/custom_videos/test/<ten_video>.mp4 --split test --stride 25
```
