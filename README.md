# UAV Video Object Detection & Tracking

Dự án xây dựng, chuẩn hóa dữ liệu và đánh giá hệ thống **Phát hiện và Truy vết đa đối tượng trên video từ Drone/UAV (UAV Video Object Detection & Multi-Object Tracking)**, hướng tới khả năng phát hiện chính xác đối tượng góc nhìn từ trên cao và duy trì nhất quán định danh ID (`#1 → #1`) xuyên suốt video bằng **Kalman Filter** và các thuật toán bám vết hiện đại (`BoT-SORT`, `ByteTrack`, `OC-SORT`).

> **Trạng thái hiện tại:** Đã hoàn thiện và merge **Tuần 2 (`feature/week_2`)** vào `main` (`508` khung hình Ground Truth 6 lớp sạch, `33.354` hộp bao, `66` vùng `ignore`, `0` trùng lặp). Hiện đang triển khai **Tuần 3** trên nhánh [`feature/week_3`](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/tree/feature/week_3) *(chưa merge vào `main`)* — đã hoàn tất chấm 2 mốc Baseline 6 lớp, huấn luyện Fine-tune Detection 3 vòng (`v1 → v2_tuned → v3_al508`), phân tích biến đổi trọng số và kiểm thử tổng quát hóa trên video độc lập `Video1.mp4`; bước kế tiếp là **Multi-Object Tracking (`BoT-SORT`/`ByteTrack`)** và chấm điểm Test độc lập chống Data Leakage.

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
│   ├── README.md                  # Mô tả dữ liệu nguồn & cấu trúc chia mức video (Video-Level Split)
│   └── raw/custom_videos/
│       ├── train/                 # visdrone_custom.mp4 (1080p, 30 FPS, 5,746 frame; 508 ảnh GT trong processed/train/)
│       ├── val/                   # Trống — nơi đặt video UAV độc lập cho tập Validation
│       └── test/                  # Trống — nơi đặt video UAV độc lập cho tập Test cuối cùng (chống Data Leakage)
├── docs/
│   ├── admin/                     # Tài liệu tham khảo / quản trị
│   ├── cvat/                      # Hướng dẫn tắt/bật & sao lưu CVAT Docker không mất dữ liệu (README.md)
│   ├── papers/
│   │   ├── Detection/             # 11 bài báo PDF (01–11: Detection, VOD, UAV Benchmarks)
│   │   ├── Tracking/              # 7 bài báo PDF (12–18: Kalman Filter, SORT..BoT-SORT, HOTA)
│   │   ├── README.md              # Tổng quan ma trận tham số & thước đo từ 18 bài báo
│   │   ├── references.md          # Danh mục 18 bài báo kèm link arXiv
│   │   └── papers_summary.md      # Tóm tắt chi tiết & ký hiệu toán học 18 bài báo
│   └── report/
│       ├── week_1_report.md       # Báo cáo Tuần 1: khảo sát & kết quả chạy thử YOLO11m trên visdrone_custom.mp4
│       ├── week_2_report.md       # Báo cáo Tuần 2 (Hoàn thiện): pipeline CVAT, 508 khung GT 6 lớp & xuất YOLO/MOT
│       ├── Detection/             # Quy ước gán nhãn 6 lớp & báo cáo baseline 4K
│       ├── Tracking/              # Chuyên đề Kalman Filter & giữ ID (kalman_filter_and_mot.md)
│       └── experiment_protocol_and_metrics.md  # Quy ước thực nghiệm & tham số đánh giá chuẩn
├── outputs/
│   ├── README.md                  # Cấu trúc thư mục lưu kết quả thực nghiệm
│   ├── gt_preview/                # Ảnh xem trước kiểm tra hộp bao GT mẫu (Tuần 2)
│   └── yolo11m_visdrone_det_img1280_visdrone_custom/  # Kết quả chạy thử baseline Tuần 1 (summary.json, per_frame.csv, samples/)
├── src/uav_vod/                   # Package Python: datasets/, metrics/, utils/
├── tools/                         # Script CLI: run_video_inference.py, extract_custom_frames.py, prelabel_cvat_jobs.py, propagate_cvat_tracks.py, export_cvat_to_yolo.py, ...
├── tests/                         # Unit tests kiểm tra code & cấu hình (pytest)
├── weights/
│   ├── README.md                  # Mô tả trọng số pretrained
│   └── pretrained/                # yolo11s_coco.pt, yolo11m_visdrone.pt, yolo11n_visdrone.pt
├── pyproject.toml                 # Khai báo package uav-vod & cấu hình pytest
└── requirements.txt               # Danh sách thư viện Python
```

---

## Tài liệu đọc nhanh trên GitHub

- **Báo cáo tiến độ Tuần 1 (chạy thử baseline YOLO11m trên `visdrone_custom.mp4`):** [week_1_report.md](docs/report/week_1_report.md)
- **Báo cáo hoàn thiện Tuần 2 (pipeline CVAT, bộ `508` khung GT 6 lớp & xuất YOLO/MOT):** [week_2_report.md](docs/report/week_2_report.md)
- **Báo cáo tiến độ Tuần 3 (đang phát triển trên nhánh `feature/week_3` — Baseline 6 lớp, Fine-tune `v1 → v2_tuned → v3_al508` & test độc lập `Video1.mp4`):** [week_3_report.md (nhánh `feature/week_3`)](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/blob/feature/week_3/docs/report/week_3_report.md)
- **Báo cáo chấm điểm Baseline 4K (`VisDrone2019-VID` `uav0000268_05773_v`):** [baseline_yolo11m_4k.md](docs/report/Detection/baseline_yolo11m_4k.md)
- **Hướng dẫn tắt / bật & sao lưu CVAT Docker không mất dữ liệu:** [docs/cvat/README.md](docs/cvat/README.md)
- **Quy ước gán nhãn 6 lớp & cấu trúc chia mức video (`train` / `val` / `test`):** [labeling_guidelines_custom.md](docs/report/Detection/labeling_guidelines_custom.md) và [visdrone_custom.yaml](configs/visdrone_custom.yaml)
- **Tổng quan tham số & thước đo từ 18 bài báo khoa học:** [docs/papers/README.md](docs/papers/README.md) · [references.md](docs/papers/references.md) · [papers_summary.md](docs/papers/papers_summary.md)
- **Chuyên đề Kalman Filter & giải pháp truy vết giữ ID (`#1 → #1`):** [kalman_filter_and_mot.md](docs/report/Tracking/kalman_filter_and_mot.md)
- **Quy ước thực nghiệm & hệ thống chỉ số đánh giá (Detection + MOT + Hiệu năng):** [experiment_protocol_and_metrics.md](docs/report/experiment_protocol_and_metrics.md) và [eval.yaml](configs/eval.yaml)

## Kiểm tra môi trường & mã nguồn

```powershell
# Chạy unit tests kiểm tra thư viện tính chỉ số và cấu hình YAML (không chạy mô hình)
pytest -v
```
