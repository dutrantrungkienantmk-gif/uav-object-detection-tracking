# Data Directory

Cấu trúc dữ liệu áp dụng nguyên tắc **chia tập ở mức video / địa điểm (Video-Level Split — chống Data Leakage tuyệt đối)**: toàn bộ khung hình của cùng một địa điểm hoặc chuyến bay chỉ nằm trong **1 phân tập duy nhất** (`train`, `val` hoặc `test`), giữ nguyên cả 5 cụm video trùng địa điểm (`01+17`, `03+10`, `04+07`, `05+06`, `16+18`) trong cùng một tập.

## 1. Phân bổ 19 video nguồn (`593.8s` — tỷ lệ `69.9% / 10.0% / 20.1%`)

*(Các tệp `.mp4` và thư mục `processed/` được lưu cục bộ, không đẩy lên Git theo `.gitignore`.)*

| Phân tập | Video trong `data/raw/custom_videos/<split>/` | Số video | Tổng thời lượng | Tỷ trọng | Ảnh đã trích trong `processed/` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`train/`** | `visdrone_custom.mp4` (`191.5s`, 1080p — đã có đủ `508` ảnh GT sạch) + 10 video mở rộng: `01_Video07s`, `17_Video38s`, `03_Video10s`, `10_Video24s`, `08_Video18s`, `09_Video19s`, `11_Video24s`, `12_Video25s`, `13_Video29s`, `14_Video29s` | **`11`** | **`415.4s`** | **`69.9%`** | **`508`** ảnh (`508` nhãn GT, `33.354` box, `66` ignore) |
| **`val/`** | `04_Video14s.mp4` (`13.8s`, 1440p), `07_Video16s.mp4` (`15.6s`, 1440p), `05_Video15s.mp4` (`14.7s`, 1080p), `06_Video15s.mp4` (`15.1s`, 1080p) | **`4`** | **`59.2s`** | **`10.0%`** | **`81`** ảnh (`~20` ảnh/video, sẵn sàng gán nhãn độc lập) |
| **`test/`** | `02_Video10s.mp4` (`10.0s`, 1080p), `15_Video31s.mp4` (`31.2s`, 4K), `16_Video34s.mp4` (`34.0s`, 1080p), `18_Video44s.mp4` (`44.0s`, 1080p) | **`4`** | **`119.2s`** | **`20.1%`** | **`151`** ảnh (`20..49` ảnh/video, giữ kín chấm điểm cuối) |
| **Tổng** | — | **`19`** | **`593.8s`** | **`100.0%`** | **`740`** ảnh (`68.6% / 10.9% / 20.4%`) |

## 2. Cấu trúc thư mục

```text
data/
├── raw/custom_videos/
│   ├── train/                     # 11 video nguồn Train (415.4s)
│   ├── val/                       # 4 video UAV độc lập cho Validation (59.2s)
│   └── test/                      # 4 video UAV độc lập cho Test cuối cùng (119.2s)
└── processed/visdrone_custom/     # Lưu cục bộ (bỏ qua trên Git theo .gitignore)
    ├── train/                     # 508 ảnh + 508 nhãn YOLO (.txt) + 66 ignore + MOT gt.txt
    ├── val/                       # 81 ảnh độc lập (images/, labels/, gt/)
    ├── test/                      # 151 ảnh độc lập (images/, labels/, gt/)
    └── train_splits/              # File chia holdout nội bộ (bootstrap_v1..v3) trong train
```

## 3. Bộ nhãn & lệnh trích khung bổ sung

- **Bộ 6 nhãn chính + `ignore`:** `0: person`, `1: boat`, `2: motorbike`, `3: bicycle`, `4: truck`, `5: car` (chi tiết tại [configs/visdrone_custom.yaml](../configs/visdrone_custom.yaml) và [labeling_guidelines_custom.md](../docs/report/Detection/labeling_guidelines_custom.md)).
- **Trích khung cho video mới bất kỳ:**

```powershell
python tools/extract_custom_frames.py --video data/raw/custom_videos/val/<ten_video>.mp4 --split val --stride 45
python tools/extract_custom_frames.py --video data/raw/custom_videos/test/<ten_video>.mp4 --split test --stride 25
```
