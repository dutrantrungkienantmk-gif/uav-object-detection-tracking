# UAV Video Object Detection & Tracking

Dự án xây dựng, chuẩn hóa dữ liệu và đánh giá hệ thống **Phát hiện và Truy vết đa đối tượng trên video từ Drone/UAV (UAV Video Object Detection & Multi-Object Tracking)**, hướng tới khả năng phát hiện chính xác đối tượng góc nhìn từ trên cao và duy trì nhất quán định danh ID (`#1 → #1`) xuyên suốt video bằng **Kalman Filter** và các thuật toán bám vết hiện đại (`BoT-SORT`, `ByteTrack`, `OC-SORT`).

> **Trạng thái hiện tại:** Đang ở giai đoạn **thiết lập dữ liệu & chuẩn hóa bộ nhãn** trên video UAV tùy chỉnh (`visdrone_custom.mp4`, `1920×1080`, `30 FPS`, `5,746` frame) — **chưa huấn luyện và chưa kiểm thử mô hình**.

---

## Bộ 6 nhãn chính đã thống nhất (`configs/visdrone_custom.yaml`)

| Class ID | Tên nhãn | Đối tượng |
| :-: | :--- | :--- |
| `0` | `person` | Người đi bộ, ngư dân, tiểu thương (gộp đứng & ngồi) |
| `1` | `boat` | Tàu cá, thuyền gỗ, thuyền vó (ôm gọn thân tàu) |
| `2` | `motorbike` | Xe máy đang di chuyển & đỗ |
| `3` | `bicycle` | Xe đạp |
| `4` | `truck` | Xe tải thùng kín / xe đông lạnh |
| `5` | `car` | Ô tô con / xe bán tải |
| — | `other` / `ignore` | Xe chuyên dụng hiếm (xe lu, xe đẩy tay), đám đông quá xa `< 12×12 px` (loại khỏi 6 lớp đánh giá) |

---

## Cấu trúc thư mục

```text
object_dectection_tracking/
├── configs/
│   ├── visdrone_custom.yaml       # Cấu hình dataset chính (6 lớp + quy tắc chia 70/10/20)
│   ├── models.yaml                # Danh mục trọng số pretrained YOLO11
│   ├── eval.yaml                  # Bộ chỉ số đánh giá (Detection + Tracking/MOT + Hiệu năng)
│   ├── train_yolo11m_vid.yaml     # Cấu hình tham khảo cho bước huấn luyện sau này
│   └── visdrone_vid.yaml          # Template chuẩn VisDrone-VID 10 lớp
├── data/
│   ├── README.md                  # Mô tả dữ liệu nguồn & quy tắc chia 70/10/20
│   └── raw/custom_videos/
│       └── visdrone_custom.mp4    # Video nguồn 1080p, 30 FPS, 5,746 frame (không đẩy .mp4 lên Git)
├── docs/
│   ├── admin/                     # Tài liệu tham khảo / quản trị
│   ├── papers/
│   │   ├── Detection/             # 11 bài báo PDF (01–11: Detection, VOD, UAV Benchmarks)
│   │   ├── Tracking/              # 7 bài báo PDF (12–18: Kalman Filter, SORT..BoT-SORT, HOTA)
│   │   ├── README.md              # Tổng quan ma trận tham số & thước đo từ 18 bài báo
│   │   ├── references.md          # Danh mục 18 bài báo kèm link arXiv
│   │   └── papers_summary.md      # Tóm tắt chi tiết & ký hiệu toán học 18 bài báo
│   └── report/
│       ├── Detection/             # Quy ước gán nhãn 6 lớp (labeling_guidelines_custom.md)
│       ├── Tracking/              # Chuyên đề Kalman Filter & giữ ID (kalman_filter_and_mot.md)
│       └── experiment_protocol_and_metrics.md  # Quy ước thực nghiệm & tham số đánh giá chuẩn
├── outputs/
│   └── README.md                  # Cấu trúc thư mục lưu kết quả khi chạy đánh giá / huấn luyện
├── src/uav_vod/                   # Package Python: datasets/, metrics/, utils/
├── tools/                         # Script CLI: prepare_visdrone_vid.py, run_baseline_diagnostic.py, export_snapshots.py
├── tests/                         # Unit tests kiểm tra code & cấu hình (pytest)
├── weights/
│   ├── README.md                  # Mô tả trọng số pretrained
│   └── pretrained/                # yolo11s_coco.pt, yolo11m_visdrone.pt, yolo11n_visdrone.pt
├── pyproject.toml                 # Khai báo package uav-vod & cấu hình pytest
└── requirements.txt               # Danh sách thư viện Python
```

---

## Tài liệu đọc nhanh trên GitHub

- **Quy ước gán nhãn 6 lớp & chia 70/10/20 cho `visdrone_custom.mp4`:** [labeling_guidelines_custom.md](docs/report/Detection/labeling_guidelines_custom.md) và [visdrone_custom.yaml](configs/visdrone_custom.yaml)
- **Tổng quan tham số & thước đo từ 18 bài báo khoa học:** [docs/papers/README.md](docs/papers/README.md) · [references.md](docs/papers/references.md) · [papers_summary.md](docs/papers/papers_summary.md)
- **Chuyên đề Kalman Filter & giải pháp truy vết giữ ID (`#1 → #1`):** [kalman_filter_and_mot.md](docs/report/Tracking/kalman_filter_and_mot.md)
- **Quy ước thực nghiệm & hệ thống chỉ số đánh giá (Detection + MOT + Hiệu năng):** [experiment_protocol_and_metrics.md](docs/report/experiment_protocol_and_metrics.md) và [eval.yaml](configs/eval.yaml)

## Kiểm tra môi trường & mã nguồn

```powershell
# Chạy unit tests kiểm tra thư viện tính chỉ số và cấu hình YAML (không chạy mô hình)
pytest -v
```
