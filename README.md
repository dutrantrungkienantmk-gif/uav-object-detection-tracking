# UAV Video Object Detection & Tracking

Dự án phát hiện và bám vết đa đối tượng trên video quay từ UAV/Drone: nhận diện 6 lớp vật thể góc nhìn trên cao bằng YOLO11m và giữ ổn định ID (`#1 → #1`) qua các khung hình bằng Kalman Filter (`BoT-SORT`, `ByteTrack`, `OC-SORT`).

> **Tiến độ hiện tại (`feature/week_3`):**
> - **Tuần 1–2 (đã merge vào `main`):** khảo sát 18 bài báo, chạy baseline `yolo11m_visdrone`, gán nhãn sạch `508` khung hình `visdrone_custom.mp4` (`33,354` box 6 lớp, `66` vùng `ignore`, `0` trùng lặp).
> - **Tuần 3 (đang làm):** đã chấm 2 baseline 6 lớp, fine-tune 3 vòng (`v1 → v2_tuned → v3_al508`), chạy thử suy luận trên video độc lập `16_Video34s.mp4`, chia lại **19 video** theo địa điểm (`69.9% / 10.0% / 20.1%`), trích `81` ảnh `val/` + `151` ảnh `test/` và kiểm định xong 4 Job `val/` trên CVAT (`8,205` box + `52` `ignore`).
> - **Việc còn lại của Tuần 3:** chốt & xuất nhãn `val/`, gán nhãn `test/` độc lập và chạy đánh giá Tracking (`BoT-SORT` / `ByteTrack`).

---

## 6 nhãn đánh giá chính (`configs/visdrone_custom.yaml`)

| Class ID | Nhãn | Mô tả |
| :-: | :--- | :--- |
| `0` | `person` | Người đi bộ, ngư dân, người bán hàng (gộp đứng và ngồi) |
| `1` | `boat` | Tàu cá, thuyền gỗ, thuyền thúng/vó (ôm gọn thân tàu, không kéo theo cần vó) |
| `2` | `motorbike` | Xe máy đang chạy hoặc đỗ |
| `3` | `bicycle` | Xe đạp |
| `4` | `truck` | Xe tải thùng kín, xe đông lạnh |
| `5` | `car` | Ô tô con, bán tải |
| - | `ignore` | Xe chuyên dụng hiếm (xe lu, xe đẩy tay) và đám đông quá nhỏ `< 12×12 px` (không tính điểm) |

---

## Cấu trúc thư mục

```text
object_dectection_tracking/
├── configs/
│   ├── visdrone_custom.yaml            # Cấu hình dataset 6 lớp
│   ├── train_visdrone_custom.yaml      # Cấu hình train Vòng 1 (v1)
│   ├── train_visdrone_custom_v2.yaml   # Cấu hình train Vòng 2 (v2_tuned)
│   ├── train_visdrone_custom_v3.yaml   # Cấu hình train Vòng 3 (v3_al508)
│   ├── models.yaml                     # Danh sách trọng số pretrained YOLO11
│   ├── eval.yaml                       # Danh sách chỉ số đánh giá (Detection + MOT)
│   ├── train_yolo11m_vid.yaml          # Cấu hình tham khảo VisDrone-VID
│   └── visdrone_vid.yaml               # Cấu hình dataset VisDrone-VID 10 lớp
├── data/
│   ├── README.md                       # Phân bổ 19 video 70/10/20 và cách trích khung
│   └── raw/custom_videos/
│       ├── train/                      # 11 video train (415.4s, gồm visdrone_custom.mp4)
│       ├── val/                        # 4 video độc lập cho Validation (59.2s)
│       └── test/                       # 4 video độc lập cho Test cuối (119.2s)
├── docs/
│   ├── cvat/README.md                  # Cách tắt, bật và sao lưu CVAT Docker
│   ├── papers/                         # 18 bài báo PDF (Detection/ 01–11, Tracking/ 12–18) + bảng tổng hợp
│   └── report/
│       ├── week_1_report.md            # Báo cáo Tuần 1
│       ├── week_2_report.md            # Báo cáo Tuần 2
│       ├── week_3_report.md            # Báo cáo Tuần 3
│       ├── Detection/                  # Quy ước gán nhãn & báo cáo Detection (Baseline, v1->v3)
│       ├── Tracking/                   # Chuyên đề Kalman Filter & MOT (kalman_filter_and_mot.md)
│       └── experiment_protocol_and_metrics.md
├── outputs/
│   ├── README.md                       # Danh mục các lượt chạy & lệnh test video
│   ├── eval/                           # Kết quả định lượng (JSON, CSV, summary.md, ảnh GT vs Pred)
│   ├── demo/                           # baseline_demo/ (mô hình gốc Tuần 1, chưa fine-tune)
│   ├── train/                          # Video kết quả trên train/visdrone_custom.mp4 (v1_demo/, v2_demo/, v3_demo/)
│   ├── val/                            # 06_Video15s/ (demo v3 trên val/06_Video15s.mp4; video .zip trên Releases)
│   ├── test/                           # 16_Video34s/ (từ test/16_Video34s.mp4; video .zip trên Releases)
│   └── gt_preview/                     # Ảnh kiểm tra hộp bao GT mẫu (Tuần 2)
├── src/uav_vod/                        # Thư viện xử lý dữ liệu & tính chỉ số
├── tools/                              # Script CLI (train, eval, inference, trích khung, CVAT)
├── tests/                              # Unit tests (pytest)
└── weights/
    ├── README.md                       # Nguồn gốc trọng số gốc & thay đổi khi fine-tune
    ├── pretrained/                     # yolo11m_visdrone.pt, yolo11s_coco.pt, yolo11n_visdrone.pt
    └── finetuned/                      # 3 vòng tự train (v1/, v2_tuned/, v3_al508/: best.pt, args.yaml, log)
```

---

## Tài liệu chính

- **Báo cáo theo tuần:** [Tuần 1](docs/report/week_1_report.md) | [Tuần 2](docs/report/week_2_report.md) | [Tuần 3](docs/report/week_3_report.md)
- **Kết quả Detection & đối chiếu GT:** [Baseline & Fine-tune `v1 → v3`](docs/report/Detection/baseline_and_v1_custom.md) | [Tóm tắt `v3` trên 75 ảnh (`summary.md`)](outputs/eval/v3_gt_vs_pred_val75/summary.md) | [Baseline 4K tham chiếu](docs/report/Detection/baseline_yolo11m_4k.md)
- **Trọng số & thay đổi mô hình:** [weights/README.md](weights/README.md)
- **Dữ liệu & quy ước gán nhãn:** [data/README.md](data/README.md) | [Video nguồn & Demo `>100 MB` (GitHub Releases `v0.3-videos`)](https://github.com/dutrantrungkienantmk-gif/uav-object-detection-tracking/releases/tag/v0.3-videos) | [labeling_guidelines_custom.md](docs/report/Detection/labeling_guidelines_custom.md) | [docs/cvat/README.md](docs/cvat/README.md)
- **Lý thuyết Tracking & thước đo:** [kalman_filter_and_mot.md](docs/report/Tracking/kalman_filter_and_mot.md) | [experiment_protocol_and_metrics.md](docs/report/experiment_protocol_and_metrics.md)
- **Tổng hợp 18 bài báo:** [docs/papers/README.md](docs/papers/README.md) | [references.md](docs/papers/references.md) | [papers_summary.md](docs/papers/papers_summary.md)

---

## Chạy thử suy luận trên một video bất kỳ

Script [tools/run_video_inference.py](tools/run_video_inference.py) chỉ chạy suy luận, không huấn luyện lại mô hình.

1. Mở terminal tại thư mục dự án:
   - PowerShell: `cd d:\object_dectection_tracking`
   - CMD: `cd /d d:\object_dectection_tracking`
2. Chạy với trọng số `v3_al508` (`imgsz=1280`, `conf=0.35`, GPU FP16):

```powershell
python tools/run_video_inference.py --video "data/raw/custom_videos/test/16_Video34s.mp4" --weights "weights/finetuned/v3_al508/weights/best.pt" --run-label "v3_test" --output-dir "outputs/test/16_Video34s" --imgsz 1280 --conf 0.35 --half --save-video --video-name "16_Video34s_v3_demo.mp4" --sample-interval-sec 10
```

Tùy chọn hay dùng:
- `--max-frames 300`: chạy thử nhanh 10 giây đầu.
- `--tracker botsort.yaml` (hoặc `bytetrack.yaml`): bật bám vết giữ `#ID`.
- `--model-key yolo11m_visdrone`: thay `--weights`/`--run-label` khi muốn so với mô hình gốc chưa fine-tune.
- `--conf 0.25`: nhạy hơn với vật nhỏ ở xa (`0.35` ít báo giả nền hơn).

Kết quả lưu vào thư mục truyền ở `--output-dir` (mặc định `outputs/<run_label>_det_img1280_<ten_video>/`), gồm video `.mp4`, `summary.json`, `per_frame.csv` và ảnh mẫu trong `samples/`.

---

## Chạy kiểm thử mã nguồn

```powershell
pytest -v
```
