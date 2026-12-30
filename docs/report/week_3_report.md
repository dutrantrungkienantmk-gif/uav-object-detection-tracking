# Báo cáo Tuần 3 — Baseline 6 Lớp, Fine-tune 3 Vòng (`v1 → v2_tuned → v3_al508`) & Tách Tập Video Độc Lập

> **Nhánh:** `feature/week_3` *(đang làm — hoàn tất xuất `val/`, làm `test/` độc lập và chấm Tracking trước khi merge vào `main`)*.

---

## 1. Tóm tắt công việc Tuần 3

### Đã hoàn thành
1. **Bộ công cụ train & đánh giá 6 lớp:**
   - [tools/eval_custom_detector.py](../../tools/eval_custom_detector.py): chấm `mAP@50`, `P/R/F1`, `Small Recall (< 32×32 px)`, phân loại lỗi `FP` (`BG/LOC/CLS/DUP`), `FN` (`S/M/L`), độ lệch pixel và `FPS`.
   - [tools/train_custom_yolo.py](../../tools/train_custom_yolo.py): tách khối có vùng đệm (`buffer = 3`), cân bằng lớp hiếm (`class_repeat_overrides`) và tự động xuất video demo (`--render-demo-video`).
   - Nâng cấp [tools/run_video_inference.py](../../tools/run_video_inference.py) để nhận trực tiếp `--weights`, `--output-dir` và `--tracker`.
2. **Chấm 2 Baseline pretrained** (`yolo11m_visdrone.pt`, `yolo11s_coco.pt`) trên cùng `60` ảnh chuẩn `bootstrap_v1_val.txt` (`3,922` GT).
3. **Fine-tune 3 vòng nối tiếp (`v1 → v2_tuned → v3_al508`)**, xuất video demo từng vòng và bảng đối chiếu `GT vs Dự đoán` trên `75` ảnh ([outputs/eval/v3_gt_vs_pred_val75/summary.md](../../outputs/eval/v3_gt_vs_pred_val75/summary.md)).
4. **Kiểm kê nguồn mô hình gốc & đo biến đổi trọng số từng nhóm tầng** tại [weights/README.md](../../weights/README.md).
5. **Chạy thử suy luận trên video ngoài tập train (`16_Video34s.mp4`, `34s`)** để kiểm tra khả năng nhận diện trên bối cảnh mới.
6. **Chuẩn hóa chia tập mức video (19 video, `69.9% / 10.0% / 20.1%`)** để chống rò rỉ dữ liệu, trích `81` ảnh `val/` + `151` ảnh `test/`, và kiểm định xong 4 Job `val/` trên CVAT (`8,205` box + `52` `ignore`).

### Việc còn lại để chốt Tuần 3
1. Lướt kiểm tra lần cuối `Job #27..#30` trên CVAT, xuất sang `data/processed/visdrone_custom/val/` và chấm lại toàn bộ `Baseline → v1 → v2 → v3` trên `81` ảnh độc lập này.
2. Gán nhãn & kiểm định `151` ảnh `test/` (`02, 15, 16, 18`) để chốt điểm đánh giá cuối không rò rỉ dữ liệu.
3. Gắn `v3_al508/weights/best.pt` (`conf = 0.35`) vào **BoT-SORT (CMC)** và **ByteTrack**, chấm bộ chỉ số Tracking (`HOTA`, `MOTA`, `IDF1`, `IDSW`, `FPS_e2e`).

---

## 2. Mô hình sửa gì so với bản gốc?

Chi tiết từng tensor xem tại [weights/README.md](../../weights/README.md):

- **Giữ nguyên:** kiến trúc 231 tầng của `YOLO11m` (Ultralytics), không sửa mã nguồn thư viện.
- **Trọng số gốc:** `weights/pretrained/yolo11m_visdrone.pt` của `dronefreak` (train trên VisDrone 11 lớp, không có `boat`).
- **Thay đổi khi fine-tune (`yolo11m_visdrone.pt` → `v3_al508`):**
  - Đổi **6 tensor cuối của nhánh phân loại** `model.23.cv3.{0,1,2}.2.{weight,bias}` từ `11 → 6` lớp (`20,061,489 → 20,057,634` tham số, giảm `3,855`).
  - Nạp `537` tensor cùng kích thước; giữ thẳng trọng số cho `3/6` lớp trùng tên (`bicycle`, `truck`, `car`) và khởi tạo mới `3/6` lớp (`person`, `motorbike`, `boat`).
  - Mở khóa toàn mạng (`freeze = None`, chỉ cố định `model.23.dfl.conv.weight` `16` tham số). Độ lệch L2 đo được sau vòng `v3`: `Backbone 20.35%`, `Neck 32.85%`, `Detect Box/DFL 11.42%`, và **`Detect Cls 56.43%`**.

---

## 3. Kết quả 3 vòng Fine-tune Detection (`v1 → v2_tuned → v3_al508`)

Bảng đầy đủ từng lớp và tham số huấn luyện xem tại [Detection/baseline_and_v1_custom.md](Detection/baseline_and_v1_custom.md).

### 3.1 So sánh trên cùng `60` ảnh chuẩn `bootstrap_v1_val.txt` (`3,922` GT)

| Mô hình | mAP@50 (6 lớp) | Precision | Recall | F1 | SmallRec (`<32²`) | `boat` AP@50 | `bicycle` AP@50 | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline 1 (`yolo11m_visdrone`) | `0.3922` | `0.8077` | `0.2774` | `0.4130` | `30.90%` | `0.0000` | `0.4127` | `31.7` |
| Baseline 2 (`yolo11s_coco`) | `0.2659` | `0.6676` | `0.1772` | `0.2801` | `6.38%` | `0.4030` | `0.0000` | `54.2` |
| Fine-tune `v1` (`292` ảnh) | `0.8059` | `0.7655` | `0.6826` | `0.7217` | `56.99%` | `0.8659` | `0.6435` | `41.4` |
| Fine-tune `v2_tuned` (`292` ảnh) | `0.7562` | **`0.8049`** | `0.6986` | **`0.7480`** | `55.81%` | **`0.8842`** | `0.2381` | `37.0` |
| `v3_al508` (`418` ảnh, `conf ≥ 0.25`) | **`0.8171`** | `0.7136` | **`0.7083`** | `0.7109` | **`57.68%`** | `0.8384` | **`0.7143`** | **`44.2`** |
| `v3_al508` (`conf ≥ 0.35`, khuyến nghị) | **`0.8171`** | `0.7768` | `0.6690` | `0.7189` | `52.72%` | `0.8384` | **`0.7143`** | **`44.0`** |

### 3.2 Cải thiện ở đoạn cuối cầu cảng (`pier_end_holdout15` — `15` ảnh, `685` GT)

Sau khi mở rộng dữ liệu lên đủ `508` ảnh (`418` ảnh train), hạ lặp `bicycle/car` từ `4×/3× → 2×/2×`, hạ `copy_paste` (`0.25 → 0.20`) và thêm `66` vùng `ignore` (xe lu đỏ):

| Chỉ số (`conf ≥ 0.25`) | `v2_tuned` | **`v3_al508`** | Thay đổi |
| :--- | :---: | :---: | :--- |
| `boat` AP@50 / Recall / F1 | `0.3328` / `27.1%` / `0.377` | **`0.8063` / `77.1%` / `0.771`** | AP@50 `+47.35%`, Recall `+50.0%` |
| `person` Recall / F1 | `58.7%` / `0.730` | **`72.0%` / `0.783`** | Recall `+13.3%`, F1 `+5.3%` |
| Small Recall (`< 32×32 px`) | `46.27%` | **`72.64%`** | `+26.37%` |
| F1 toàn cục / Bỏ sót (`FN`) | `0.7216` / `278` | **`0.8344` / `113`** | F1 `+11.28%`, giảm `59.4%` FN |
| Báo nhầm xe lu đỏ (`ignore`) → `boat` | Có (`0.77`) | **`0`** | Không còn báo nhầm |

Đối chiếu chi tiết `75` ảnh (`GT vs Pred`, `TP/FP/FN` và ảnh minh họa) xem tại [outputs/eval/v3_gt_vs_pred_val75/summary.md](../../outputs/eval/v3_gt_vs_pred_val75/summary.md).

---

## 4. Chạy thử suy luận trên video ngoài tập train (`16_Video34s.mp4`)

Chạy thuần suy luận `v3_al508` (`conf = 0.35`, `imgsz = 1280`) trên video `data/raw/custom_videos/test/16_Video34s.mp4` (`1920×1080`, `30 FPS`, `1,020` frame = `34s`):

- **Kết quả ([outputs/test/16_Video34s/summary.json](../../outputs/test/16_Video34s/summary.json)):** `9,201` box (`9.02` box/frame, cao nhất `21` ở `f670`): `boat 8,146`, `car 679`, `motorbike 282`, `person 67`, `truck 21`, `bicycle 6`; tốc độ `17.4 FPS_det` (`13.9 FPS_e2e`).
- **Kiểm tra trực quan ([samples/](../../outputs/test/16_Video34s/samples/)):** không bị báo giả trên mái tôn nhà dân ven sông, bắt tốt tàu cá dọc sông và xe trên đường ven sông; một số thuyền nhỏ không mui sát bờ còn sót ở ngưỡng `0.35` (sẽ đo cụ thể sau khi có GT tập `test/`).

---

## 5. Cập nhật ngày 29/12/2026 — Chia 19 video 70/10/20 & gán nhãn `val/` độc lập

- **Dọn kho mã nguồn (trên cả `main` và `feature/week_3`):** đồng bộ trạng thái Tuần 3 lên `main`; xóa toàn bộ comment thừa trong `configs/*.yaml`, `tools/*.py`, `.gitignore`, `requirements.txt` (`pytest 12/12` pass).
- **Chia 19 video theo địa điểm (`593.8s`, tỷ lệ `69.9% / 10.0% / 20.1%`):**
  - Gom `508` ảnh GT của `visdrone_custom.mp4` vào `data/processed/visdrone_custom/train/` và sửa lại đường dẫn trong `train_splits/` cùng `configs/train_visdrone_custom_v3.yaml`.
  - Xem trực quan 18 video UAV mới, giữ nguyên **5 cặp trùng địa điểm** (`01+17`, `03+10`, `04+07`, `05+06`, `16+18`) trong cùng phân tập:
    - **`train/` (`11` video, `415.4s`, `69.9%`):** `visdrone_custom.mp4` (`508` ảnh GT) + `01, 03, 08, 09, 10, 11, 12, 13, 14, 17`.
    - **`val/` (`4` video độc lập, `59.2s`, `10.0%`):** `04_Video14s`, `05_Video15s`, `06_Video15s`, `07_Video16s` — đã trích **`81` ảnh**.
    - **`test/` (`4` video độc lập, `119.2s`, `20.1%`):** `02_Video10s`, `15_Video31s`, `16_Video34s`, `18_Video44s` — đã trích **`151` ảnh**.
- **Pre-label & kiểm định 4 Job `val/` trên CVAT (`81` ảnh):**
  - Chạy pre-label cắt lát 2×2 kết hợp `yolo11m_visdrone` + `v3_al508` + `COCO`, tắt hoàn toàn nội suy khung ảo (`max_age = 0`) để không tạo box rỗng khi drone di chuyển.
  - Soi lại bằng ảnh thu nhỏ và phóng to: xóa các box giả (bóng nước, xe đẩy sắt, vũng cát, ghế/dù bãi biển, tàu nhận nhầm xe tải), thu gọn vùng `ignore` ở `Job #29` và khoanh `ignore` cho đám đông xa `< 12×12 px`.
  - Đã sao lưu đủ JSON 10 Job + dump PostgreSQL (`1.83 MB`, `checkpoint_20261229_2227`):

| Job CVAT | Video (`số ảnh`) | Box 6 lớp | `ignore` | Kiểm định (`dead / gaps / oob / in_ign / dup60`) |
| :--- | :--- | :--- | :---: | :---: |
| Job #27 | `val_04_Video14s` (`20`) | `1,948` person, `9` motorbike, `2` boat | `20` | `0 / 0 / 0 / 0 / 0` |
| Job #28 | `val_05_Video15s` (`20`) | `847` person, `1,000` boat | `0` | `0 / 0 / 0 / 0 / 0` |
| Job #29 | `val_06_Video15s` (`21`) | `750` boat, `148` person, `28` truck | `6` | `0 / 0 / 0 / 0 / 0` |
| Job #30 | `val_07_Video16s` (`20`) | `3,473` person | `26` | `0 / 0 / 0 / 0 / 0` |
| **Tổng `val/`** | **`81` ảnh độc lập** | **`8,205` box** | **`52`** | **Sạch lỗi kỹ thuật** |
