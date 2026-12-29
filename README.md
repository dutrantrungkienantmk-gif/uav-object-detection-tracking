# UAV Video Object Detection & Tracking

Dự án xây dựng, chuẩn hóa dữ liệu và đánh giá hệ thống **Phát hiện và Truy vết đa đối tượng trên video từ Drone/UAV (UAV Video Object Detection & Multi-Object Tracking)**, hướng tới khả năng phát hiện chính xác đối tượng góc nhìn từ trên cao và duy trì nhất quán định danh ID (`#1 → #1`) xuyên suốt video bằng **Kalman Filter** và các thuật toán bám vết hiện đại (`BoT-SORT`, `ByteTrack`, `OC-SORT`).

> **Trạng thái hiện tại:** Đã hoàn thiện và merge **Tuần 2 (`feature/week_2`)** vào `main` (`508` khung hình Ground Truth 6 lớp sạch, `33.354` box, `0` trùng lặp). Hiện đang phát triển **Tuần 3** trên nhánh **`feature/week_3`** — đã hoàn tất 2 mốc Baseline, 3 vòng Fine-tune Detection (`v1 → v2_tuned → v3_al508`), kiểm thử độc lập `Video1.mp4`, chuẩn hóa cấu trúc **Video-Level Split `19` video (`69.9% / 10.0% / 20.1%`)**, trích `81` ảnh `val/` + `151` ảnh `test/` và kiểm định đa vòng 4 Job `val/` trên CVAT (`8,205` box sạch + `52` vùng `ignore`); bước kế tiếp là xuất `val/`, làm `test/` độc lập và chấm **Multi-Object Tracking (`BoT-SORT`/`ByteTrack`)**.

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
│   ├── visdrone_custom.yaml              # Cấu hình dataset chính (6 lớp + quy tắc chia)
│   ├── train_visdrone_custom.yaml        # Cấu hình Fine-tune Vòng 1 (v1)
│   ├── train_visdrone_custom_v2.yaml     # Cấu hình Fine-tune Vòng 2 chống overfit (v2_tuned)
│   ├── train_visdrone_custom_v3.yaml     # Cấu hình Fine-tune Vòng 3 Active Learning 508 khung (v3_al508)
│   ├── models.yaml                       # Danh mục trọng số pretrained YOLO11
│   ├── eval.yaml                         # Bộ chỉ số đánh giá (Detection + Tracking/MOT + Hiệu năng)
│   ├── train_yolo11m_vid.yaml            # Cấu hình tham khảo cho VisDrone-VID
│   └── visdrone_vid.yaml                 # Template chuẩn VisDrone-VID 10 lớp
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
│       ├── week_3_report.md       # Báo cáo Tuần 3 (WIP): Baseline, Fine-tune v1->v2->v3, kiểm thử Video1 & Tracking
│       ├── Detection/             # Quy ước gán nhãn 6 lớp & báo cáo Baseline / Fine-tune v1->v3
│       ├── Tracking/              # Chuyên đề Kalman Filter & giữ ID (kalman_filter_and_mot.md)
│       └── experiment_protocol_and_metrics.md  # Quy ước thực nghiệm & tham số đánh giá chuẩn
├── outputs/
│   ├── README.md                  # Cấu trúc thư mục lưu kết quả thực nghiệm & lệnh test video
│   ├── eval/                      # Kết quả định lượng JSON & ảnh GT vs Dự đoán (`v1_val60`, `v2_val60`, `v3_gt_vs_pred_val75`, ...)
│   ├── train/                     # Log & biểu đồ từng giai đoạn (`v1/`, `v2_tuned/`, `v3_al508/`; bỏ qua `*.pt` nặng)
│   ├── v1_demo/                   # Video demo Vòng 1 (`train_v1_demo.mp4` cục bộ + `summary.json`, `samples/`)
│   ├── v2_demo/                   # Video demo Vòng 2 (`train_v2_demo.mp4` cục bộ + `summary.json`, `samples/`)
│   ├── v3_demo/                   # Video demo Vòng 3 (`train_v3_demo.mp4` cục bộ + `summary.json`, `samples/`)
│   ├── test_Video1/               # Kiểm thử độc lập `Video1_v3_demo.mp4` (Zero Data Leakage)
│   ├── gt_preview/                # Ảnh xem trước hộp bao GT mẫu (Tuần 2)
│   └── yolo11m_visdrone_det_img1280_visdrone_custom/  # Baseline Tuần 1 (giữ nguyên link báo cáo Tuần 1)
├── src/uav_vod/                   # Package Python: datasets/, metrics/, utils/
├── tools/                         # Script CLI: run_video_inference.py, export_cvat_to_yolo.py, train_custom_yolo.py, eval_custom_detector.py, ...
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
- **Báo cáo tiến độ Tuần 3 (Baseline 6 lớp, Fine-tune `v1 → v2_tuned → v3_al508` & test độc lập `Video1.mp4`):** [week_3_report.md](docs/report/week_3_report.md)
- **Báo cáo định lượng chi tiết Baseline & 3 vòng Fine-tune (`v1 → v2_tuned → v3_al508`):** [baseline_and_v1_custom.md](docs/report/Detection/baseline_and_v1_custom.md)
- **Nguồn gốc & chi tiết thay đổi trọng số (`11 → 6` lớp, bảng biến đổi L2 từng nhóm tầng):** [weights/README.md](weights/README.md)
- **Báo cáo chấm điểm Baseline 4K (`VisDrone2019-VID` `uav0000268_05773_v`):** [baseline_yolo11m_4k.md](docs/report/Detection/baseline_yolo11m_4k.md)
- **Hướng dẫn tắt / bật & sao lưu CVAT Docker không mất dữ liệu:** [docs/cvat/README.md](docs/cvat/README.md)
- **Quy ước gán nhãn 6 lớp & cấu trúc chia mức video (`train` / `val` / `test`):** [labeling_guidelines_custom.md](docs/report/Detection/labeling_guidelines_custom.md) và [visdrone_custom.yaml](configs/visdrone_custom.yaml)
- **Tổng quan tham số & thước đo từ 18 bài báo khoa học:** [docs/papers/README.md](docs/papers/README.md) · [references.md](docs/papers/references.md) · [papers_summary.md](docs/papers/papers_summary.md)
- **Chuyên đề Kalman Filter & giải pháp truy vết giữ ID (`#1 → #1`):** [kalman_filter_and_mot.md](docs/report/Tracking/kalman_filter_and_mot.md)
- **Quy ước thực nghiệm & hệ thống chỉ số đánh giá (Detection + MOT + Hiệu năng):** [experiment_protocol_and_metrics.md](docs/report/experiment_protocol_and_metrics.md) và [eval.yaml](configs/eval.yaml)

## Chạy kiểm thử trên một video bất kỳ (`tools/run_video_inference.py`)

Công cụ [tools/run_video_inference.py](tools/run_video_inference.py) chỉ thực hiện **suy luận (*inference*)**, không huấn luyện lại và không làm thay đổi trọng số mô hình.

1. **Vào đúng thư mục dự án** (tránh chạy từ `C:\Windows\system32`):
   - **PowerShell:** `cd d:\object_dectection_tracking`
   - **CMD:** `cd /d d:\object_dectection_tracking`
2. **Chạy 1 dòng với trọng số mới nhất (`v3_al508`, `imgsz=1280`, `conf=0.35`, GPU FP16)** — chỉ cần thay đường dẫn ở `--video` và tên file xuất ở `--video-name`:

```powershell
cd d:\object_dectection_tracking; python tools/run_video_inference.py --video "C:\Users\DuKien\Downloads\Video\Video1.mp4" --weights "outputs/train/v3_al508/weights/best.pt" --run-label "v3_test" --output-dir "outputs/test_Video1" --imgsz 1280 --conf 0.35 --half --save-video --video-name "Video1_v3_demo.mp4" --sample-interval-sec 10
```

3. **Các tùy chọn mở rộng thường dùng:**
   - **Test nhanh 10 giây đầu (300 frame):** thêm `--max-frames 300`.
   - **Chạy kèm Tracking giữ `#ID` (BoT-SORT / ByteTrack):** thêm `--tracker botsort.yaml` (hoặc `--tracker bytetrack.yaml`).
   - **Đối chứng với mô hình gốc chưa fine-tune:** thay `--weights ... --run-label ...` bằng `--model-key yolo11m_visdrone`.
   - **Điều chỉnh độ nhạy:** hạ `--conf 0.25` để bắt thêm đối tượng rất nhỏ ở xa; giữ `--conf 0.35` *(khuyến nghị)* để lọc tốt báo giả nền.
4. **Đầu ra tự động lưu tại `outputs/<run_label>_det_img1280_<ten_video>/`:** gồm video kết quả `.mp4`, `summary.json`, `per_frame.csv` và ảnh chụp mẫu trong `samples/`.

---

## Kiểm tra môi trường & mã nguồn

```powershell
# Chạy unit tests kiểm tra thư viện tính chỉ số và cấu hình YAML (không chạy mô hình)
pytest -v
```
