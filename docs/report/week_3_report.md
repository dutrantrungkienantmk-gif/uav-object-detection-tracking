# Báo cáo Tiến độ Tuần 3 — Chấm Mốc Baseline 6 Lớp, Huấn luyện Fine-tune Detection 3 Vòng (`v1 → v2_tuned → v3_al508`) & Kiểm thử Độc lập Không Rò Rỉ Dữ liệu

> **Nhánh phát triển:** `feature/week_3` *(rẽ nhánh từ `main` sau khi hoàn thiện và merge `feature/week_2` với trọn bộ `508` khung hình GT sạch — đang tiếp tục phát triển phần Multi-Object Tracking & Đánh giá video độc lập trước khi merge `main`)*.

---

## 1. Mục tiêu & Tóm tắt kết quả đã đạt được trong Tuần 3

Tiếp nối bộ dữ liệu Ground Truth 6 lớp đã hoàn thiện ở Tuần 2 ([week_2_report.md](week_2_report.md)), Tuần 3 tập trung vào **giai đoạn Huấn luyện & Đánh giá Detection** và kiểm chứng khả năng tổng quát hóa thực tế:

- **Đã hoàn thành:**
  1. Xây dựng bộ công cụ huấn luyện & đánh giá chuẩn hóa:
     - [tools/eval_custom_detector.py](../../tools/eval_custom_detector.py): chấm điểm định lượng 6 lớp (`mAP@50`, `P/R/F1`, `SmallRec < 32×32 px`, phân rã lỗi `FP_BG/LOC/CLS/DUP`, `FN_S/M/L`, `FPS_det`).
     - [tools/train_custom_yolo.py](../../tools/train_custom_yolo.py): hỗ trợ tách khối thời gian có vùng đệm (`buffer = 3`), gộp đa phân đoạn Active Learning (`source_splits`), nhân bản lớp hiếm có kiểm soát (`class_repeat_overrides`) và tự động xuất video demo theo từng vòng (`--render-demo-video`).
     - Nâng cấp [tools/run_video_inference.py](../../tools/run_video_inference.py) hỗ trợ truyền trực tiếp `--weights`, `--run-label`, `--video-name` và bật Tracking (`--tracker botsort.yaml`).
  2. Chấm điểm công bằng **2 mốc Baseline pretrained** (`yolo11m_visdrone.pt`, `yolo11s_coco.pt`) trên cùng tập `60` ảnh chuẩn `bootstrap_v1_val.txt` (`3,922` GT).
  3. Thực hiện **3 vòng huấn luyện Fine-tune YOLO11m 6 lớp có phân tích lỗi nối tiếp** (`train/v1 → train/v2_tuned → train/v3_al508`), xuất trọn bộ video demo theo từng giai đoạn (`outputs/v1_demo/train_v1_demo.mp4`, `outputs/v2_demo/train_v2_demo.mp4`, `outputs/v3_demo/train_v3_demo.mp4`) và bộ **75 ảnh đối chiếu `GT vs Dự đoán`** (`outputs/eval/v3_gt_vs_pred_val75/`).
  4. Minh bạch hóa đầy đủ **nguồn gốc mô hình gốc & định lượng biến đổi trọng số từng nhóm tầng** trong [weights/README.md](../../weights/README.md) và [Detection/baseline_and_v1_custom.md](Detection/baseline_and_v1_custom.md).
  5. Kiểm thử suy luận (*inference only*, tuyệt đối không huấn luyện) trên **video UAV hoàn toàn mới `Video1.mp4`** (`1,020` frame = `34s`), xác nhận khả năng tổng quát hóa ngoài phân phối (Zero Data Leakage).
- **Hạng mục tiếp theo để hoàn thiện Tuần 3 trước khi merge `main`:**
  - Tích hợp trọng số `v3_al508/weights/best.pt` (`conf = 0.35`) vào bộ bám vết **Multi-Object Tracking (`BoT-SORT` có bù chuyển động camera CMC / `ByteTrack`)**, chấm bộ chỉ số MOT (`HOTA`, `MOTA`, `IDF1`, `IDSW`) từ tệp `gt/gt.txt`.
  - Gán nhãn Ground Truth cho tập video độc lập (`Video1.mp4` + video bổ sung) chỉ phục vụ **chấm điểm `Val`/`Test` cuối cùng không rò rỉ dữ liệu**.

---

## 2. Nguồn gốc mô hình gốc & Chi tiết biến đổi trọng số

Xem chi tiết trích dẫn học thuật và từng tensor tại [weights/README.md](../../weights/README.md):

- **Kiến trúc nền:** Giữ nguyên kiến trúc 231 lớp của **YOLO11m** (*Ultralytics, 2024*), không sửa mã nguồn lõi thư viện.
- **Trọng số khởi tạo chính:** `weights/pretrained/yolo11m_visdrone.pt` của tác giả **`dronefreak`** *(Saumya Saksena, HuggingFace `dronefreak/visdrone-yolo11m`, huấn luyện 100 epoch trên VisDrone 11 lớp, không có `boat`)*.
- **Thay đổi cụ thể trên trọng số khi Fine-tune (`yolo11m_visdrone.pt` → `v3_al508/weights/best.pt`):**
  - Đổi kích thước đúng **6 tensor cuối của nhánh phân loại `model.23.cv3.{0,1,2}.2.{weight,bias}`** từ `11 → 6` lớp (`20,061,489 → 20,057,634` tham số, giảm `3,855` tham số).
  - Nạp toàn bộ `537` tensor cùng kích thước; `cls_remap = True` kế thừa thẳng hàng trọng số cho `3/6` lớp trùng tên (`bicycle`, `truck`, `car`) và khởi tạo mới `3/6` lớp (`person`, `motorbike`, `boat`).
  - **Mở khóa toàn mạng (`freeze = None`, chỉ cố định `model.23.dfl.conv.weight` `16` tham số):** độ lệch tương đối `‖W_v3 − W_base‖₂ / ‖W_base‖₂` đo thực tế là `Backbone (0–10): 20.35%`, `Neck (11–22): 32.85%`, `Detect Box/DFL (23.cv2): 11.42%`, và mạnh nhất ở **`Detect Cls (23.cv3): 56.43%`**.

---

## 3. Tóm tắt tiến trình 3 vòng Fine-tune Detection (`v1 → v2_tuned → v3_al508`)

Chi tiết toàn bộ bảng siêu tham số và kết quả từng lớp xem tại [Detection/baseline_and_v1_custom.md](Detection/baseline_and_v1_custom.md).

### 3.1 So sánh trên cùng `60` ảnh chuẩn `bootstrap_v1_val.txt` (`3,922` GT, `0` ảnh trùng train)

| Mốc mô hình | mAP@50 (6 lớp) | Precision | Recall | F1 | SmallRec (`<32²`) | `boat` AP@50 | `bicycle` AP@50 | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline 1 (`yolo11m_visdrone`) | `0.3922` | `0.8077` | `0.2774` | `0.4130` | `30.90%` | `0.0000` | `0.4127` | `31.7` |
| Baseline 2 (`yolo11s_coco`) | `0.2659` | `0.6676` | `0.1772` | `0.2801` | `6.38%` | `0.4030` | `0.0000` | `54.2` |
| Fine-tune `v1` (`292` ảnh) | `0.8059` | `0.7655` | `0.6826` | `0.7217` | `56.99%` | `0.8659` | `0.6435` | `41.4` |
| Fine-tune `v2_tuned` (`292` ảnh, chống overfit) | `0.7562` | **`0.8049`** | `0.6986` | **`0.7480`** | `55.81%` | **`0.8842`** | `0.2381` | `37.0` |
| **`v3_al508` (`418` ảnh AL, `conf ≥ 0.25`)** | **`0.8171`** | `0.7136` | **`0.7083`** | `0.7109` | **`57.68%`** | `0.8384` | **`0.7143`** | **`44.2`** |
| `v3_al508` (`conf ≥ 0.35`, khuyến nghị vận hành) | **`0.8171`** | `0.7768` | `0.6690` | `0.7189` | `52.72%` | `0.8384` | **`0.7143`** | **`44.0`** |

### 3.2 Đột phá ở vùng cuối cầu cảng (`pier_end_holdout15` — `15` ảnh `test[70..84]`, `685` GT)

Mở rộng dữ liệu Active Learning lên đủ `508` khung hình (`418` ảnh train, `+43.2%`), hạ cân bằng `bicycle/car` từ `4×/3× → 2×/2×`, hạ nhẹ `copy_paste` (`0.25 → 0.20`) và bổ sung `66` vùng `ignore` (xe lu đỏ) mang lại cải thiện nhảy vọt ở đoạn cuối video:

| Chỉ số (`conf ≥ 0.25`) | `v2_tuned` | **`v3_al508`** | Mức cải thiện |
| :--- | :---: | :---: | :--- |
| **`boat` AP@50 / Recall / F1** | `0.3328` / `27.1%` / `0.377` | **`0.8063` / `77.1%` / `0.771`** | **AP@50 ×2.42 (`+47.35%`), Recall `+50.0%`** |
| **`person` Recall / F1** | `58.7%` / `0.730` | **`72.0%` / `0.783`** | **Recall `+13.3%`, F1 `+5.3%`** |
| **Small-Object Recall (`< 32×32 px`)** | `46.27%` | **`72.64%`** | **`+26.37%`** |
| **F1 toàn cục / Bỏ sót (`FN`)** | `0.7216` / `278` | **`0.8344` / `113`** | **F1 `+11.28%`, giảm `59.4%` bỏ sót** |
| **Báo giả xe lu đỏ (`ignore`) → `boat`** | Có (`boat 0.77`) | **0 (loại bỏ 100%)** | Học đúng hard-negative từ nhãn `ignore` |

---

## 4. Kiểm thử tổng quát hóa trên video độc lập `Video1.mp4` (Zero Data Leakage)

Để kiểm chứng mô hình `v3_al508` **không bị học vẹt** bối cảnh `visdrone_custom.mp4`, đã chạy kiểm thử thuần suy luận (*inference only*, không huấn luyện) trên video UAV độc lập `Video1.mp4` (`1920×1080`, `30 FPS`, `1,020` frame = `34s`, `conf = 0.35`, `imgsz = 1280`):

- **Thống kê đầu ra ([outputs/test_Video1/summary.json](../../outputs/test_Video1/summary.json)):** tổng `9,201` detection (`avg 9.02/frame`, `max 21 @ f670`): `boat: 8,146 (88.53%, mean_conf 0.659)`, `car: 679 (7.38%)`, `motorbike: 282 (3.06%)`, `person: 67`, `truck: 21`, `bicycle: 6`, tốc độ `17.4 FPS` det (`13.9 FPS` end-to-end).
- **Đánh giá trực quan trên ảnh mẫu ([samples/](../../outputs/test_Video1/samples/)):**
  - **0 báo giả trên hàng trăm mái tôn khu dân cư ven sông** (chứng tỏ khả năng loại trừ hậu cảnh mới rất tốt ở ngưỡng `conf = 0.35`).
  - Nhận diện chính xác hàng loạt tàu cá dọc sông (`boat 0.54–0.83`), kể cả tàu nằm xa khuất sau dãy nhà, và bắt đúng ô tô/xe máy nhỏ trên trục đường ven sông.
  - Điểm cần cải thiện thêm: một vài thuyền nhỏ không mui sát bờ còn bị bỏ sót ở ngưỡng `0.35` (sẽ được lượng hóa chính xác khi gán nhãn `Video1.mp4` làm tập Test độc lập).

---

## 5. Bước tiếp theo trong nhánh `feature/week_3`

1. **Triển khai & đánh giá Multi-Object Tracking:** chạy `v3_al508/weights/best.pt` (`conf = 0.35`) kết hợp **BoT-SORT (CMC)** và **ByteTrack** trên `visdrone_custom.mp4` và `Video1.mp4`, xuất video giữ ID (`#1 → #1`) và chấm bộ thước đo MOT (`HOTA`, `MOTA`, `IDF1`, `IDSW`) trên `gt/gt.txt`.
2. **Hoàn thiện bộ Validation & Test độc lập chống Data Leakage:** Đưa các video UAV độc lập vào 2 thư mục trống `data/raw/custom_videos/val/` và `data/raw/custom_videos/test/`, trích khung bằng `tools/extract_custom_frames.py --split val|test` và gán nhãn Ground Truth (chỉ dùng để đánh giá, tuyệt đối không đưa vào `train/`) để chốt bảng so sánh cuối cùng chuẩn học thuật `Baseline → v1 → v2_tuned → v3_al508`.
