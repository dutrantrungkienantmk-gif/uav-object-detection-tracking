# UAV Video Object Detection & Tracking

Dự án nghiên cứu và đánh giá bài toán **Phát hiện và Truy vết đa đối tượng trên video từ Drone/UAV (UAV Video Object Detection & Multi-Object Tracking)** trên bộ dữ liệu `VisDrone2019-VID`, hỗ trợ đầy đủ chỉ số phát hiện (`IoU`, `TP/FP/FN`, `Precision`, `Recall`, `F1`, `mAP@50`, `GT Object Cardinality`) và chuẩn bám vết giữ ID (`HOTA`, `MOTA`, `IDF1`, `IDSW`).

## Cấu trúc thư mục (tinh gọn, dễ tìm kiếm)

```text
object_dectection_tracking/
├── configs/                       # 4 file cấu hình phẳng: models.yaml, visdrone_vid.yaml, train_yolo11m_vid.yaml, eval.yaml
├── data/
│   └── raw/visdrone_vid/          # Dữ liệu gốc VisDrone2019-VID (tự sinh data/processed/ khi chạy prepare_visdrone_vid.py)
├── docs/
│   ├── admin/                     # Tài liệu tham khảo / quản trị
│   ├── papers/
│   │   ├── Detection/             # 11 bài báo PDF (01–11: Detection, VOD, UAV Benchmarks)
│   │   ├── Tracking/              # 7 bài báo PDF (12–18: Kalman Filter, SORT..BoT-SORT, HOTA)
│   │   ├── README.md              # Bảng tổng quan tham số & thước đo từ 18 bài báo (hiển thị ngay trên GitHub)
│   │   ├── references.md          # Mục lục chung 18 bài báo
│   │   └── papers_summary.md      # Tóm tắt & hệ thống ký hiệu 18 bài báo
│   └── report/
│       ├── Detection/             # Báo cáo thực nghiệm phát hiện đối tượng (baseline_yolo11m_4k.md)
│       ├── Tracking/              # Báo cáo chuyên đề Kalman Filter & MOT (kalman_filter_and_mot.md)
│       └── experiment_protocol_and_metrics.md  # Quy ước dữ liệu 70/10/20 & tham số đánh giá chung
├── outputs/
│   └── <run_tag>/                 # Gom trọn bộ 1 lần chạy: demo.mp4, summary.json, per_frame.csv, preds.json, error_cases/
├── src/uav_vod/                   # Package Python chính: datasets/, metrics/, utils/
├── tools/                         # 3 script CLI phẳng: run_baseline_diagnostic.py, prepare_visdrone_vid.py, export_snapshots.py
├── tests/                         # Unit tests (pytest)
├── weights/
│   └── pretrained/                # Trọng số pretrained (.pt)
├── pyproject.toml                 # Khai báo package uav-vod & cấu hình pytest
└── requirements.txt               # Danh sách thư viện cài đặt nhanh
```

## Lệnh sử dụng nhanh

```powershell
# Chạy đánh giá baseline & xuất video demo vào outputs/<run_tag>/
python tools/run_baseline_diagnostic.py --model-key yolo11m_visdrone --save-video

# Xem trước phân hoạch dữ liệu chuẩn 56/7/17 (~70/10/20) không ghi file
python tools/prepare_visdrone_vid.py --dry-run

# Chạy bộ kiểm thử đơn vị
pytest -v
```

## Quy ước thực nghiệm

- Giữ nguyên dữ liệu gốc trong `data/raw/visdrone_vid/`; dữ liệu đã chuyển sang định dạng YOLO được xuất vào `data/processed/visdrone_vid/` khi chạy `tools/prepare_visdrone_vid.py`.
- **Phân hoạch dữ liệu theo chuỗi (không rò rỉ theo frame):** Giữ phân hoạch chuẩn VisDrone2019-VID (`56 Train / 7 Val / 17 Test-dev` ≈ `70% / 10% / 20%`), lấy mẫu `train_stride=4`, giữ `100%` frame ở Val/Test, mask `ignored_regions` chỉ trên tập Train và cân bằng lớp hiếm bằng `train_balanced.txt`.
- Xem chi tiết quy ước phân hoạch, chiến lược huấn luyện và bộ chỉ số đánh giá (Detection + Multi-Object Tracking + Hiệu năng) tại [experiment_protocol_and_metrics.md](docs/report/experiment_protocol_and_metrics.md) và [eval.yaml](configs/eval.yaml).
- Xem tổng quan ma trận tham số & thước đo từ 18 bài báo tại [docs/papers/README.md](docs/papers/README.md) (cùng [references.md](docs/papers/references.md) và [papers_summary.md](docs/papers/papers_summary.md)).
- Xem báo cáo chuyên đề tại [baseline_yolo11m_4k.md](docs/report/Detection/baseline_yolo11m_4k.md) và [kalman_filter_and_mot.md](docs/report/Tracking/kalman_filter_and_mot.md).
- Mỗi lần chạy đánh giá lưu gọn trong `outputs/<run_tag>/` (`demo.mp4`, `summary.json`, `per_frame.csv`, `preds.json`, `error_cases/`).
