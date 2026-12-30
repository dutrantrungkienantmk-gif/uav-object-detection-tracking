# Đánh giá Baseline 6 Lớp & Fine-tune 3 Vòng (`v1 → v2_tuned → v3_al508`) trên `visdrone_custom`

Tài liệu đối chiếu **2 mốc Baseline pretrained** (`yolo11m_visdrone.pt`, `yolo11s_coco.pt`) với **3 vòng Fine-tune YOLO11m 6 lớp** (`v1`, `v2_tuned`, `v3_al508`) trên cùng bộ chỉ số chuẩn ([experiment_protocol_and_metrics.md](../experiment_protocol_and_metrics.md)).

> **Lưu ý về phạm vi tập kiểm định nội bộ:** Hai tập `bootstrap_v1_val` (`60` ảnh, `3,922` GT) và `pier_end_holdout15` (`15` ảnh, `685` GT) được tách thành các khối liền nhau có vùng đệm `3` frame từ cùng video `visdrone_custom.mp4` để so sánh nhanh giữa các vòng train. Đây **chưa phải kết quả đánh giá cuối chống rò rỉ dữ liệu** - điểm cuối sẽ được chấm lại trên 4 video `val/` (`81` ảnh) và 4 video `test/` (`151` ảnh) hoàn toàn độc lập bằng cùng script [eval_custom_detector.py](../../../tools/eval_custom_detector.py).

---

## 1. Nguồn gốc mô hình & các thay đổi khi Fine-tune

### 1.1 Trọng số gốc
- **Kiến trúc:** `YOLO11m` / `YOLO11s` của Ultralytics (2024), giữ nguyên 231 tầng (`Backbone C3k2/SPPF/C2PSA`, `Neck PAN-FPN`, đầu `Detect` `P3/P4/P5`), không sửa mã nguồn thư viện.
- **Trọng số khởi tạo chính (`weights/pretrained/yolo11m_visdrone.pt`):** do `dronefreak` (Saumya Saksena) huấn luyện trên **VisDrone** (`11` lớp, `100` epoch, `imgsz=1280`, `20,061,489` tham số, **không có `boat`**).
- **Trọng số đối chứng (`weights/pretrained/yolo11s_coco.pt`):** bản chính thức Ultralytics `v8.3.0` train trên **MS COCO** (`80` lớp - có `boat`, `imgsz=640`, `9.46M` tham số).

### 1.2 Các điểm sửa so với bản gốc
1. **Đổi đầu ra phân loại `11 → 6` lớp & fine-tune toàn mạng** (xem chi tiết từng tensor tại [weights/README.md](../../../weights/README.md)):
   - Đổi `6` tensor cuối `model.23.cv3.{0,1,2}.2.{weight,bias}` từ `(11, 256, 1, 1)/(11,)` sang `(6, 256, 1, 1)/(6,)` (`20,061,489 → 20,057,634` tham số).
   - Nạp nguyên `537` tensor cùng kích thước; giữ lại trọng số `3/6` lớp trùng tên (`bicycle`, `truck`, `car`) và khởi tạo mới `3/6` lớp (`person`, `motorbike`, `boat`).
   - Mở khóa toàn mạng (`freeze = None`, trừ hằng số DFL `16` tham số). Đo độ lệch L2 thực tế giữa bản gốc và `v3_al508`: `Backbone 20.35%`, `Neck 32.85%`, `Box/DFL 11.42%`, **`Cls 56.43%`**.
2. **Điều chỉnh dữ liệu & siêu tham số cho vật nhỏ UAV:** xem bảng so sánh ở Mục 1.3.
3. **Công cụ đi kèm:** trích khung (`extract_custom_frames.py`), pre-label CVAT (`prelabel_cvat_jobs.py`), xuất YOLO/MOT (`export_cvat_to_yolo.py`), chia tập + cân bằng lớp (`train_custom_yolo.py`) và chấm phân rã lỗi (`eval_custom_detector.py`).

### 1.3 So sánh thông số: Bản gốc (`dronefreak`) vs 3 vòng Fine-tune

| Tham số | Bản gốc (`dronefreak`) | `v1` | `v2_tuned` | **`v3_al508`** | Lý do chỉnh |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Kiến trúc lõi (`YOLO11m`, 231 tầng) | Gốc | Giữ nguyên | Giữ nguyên | Giữ nguyên | Không sửa mã nguồn lõi |
| Số lớp đầu ra (`Detect.cv3.*.2`) | `11` (không có `boat`) | `6` (thêm `boat`) | `6` | `6` | Phù hợp bối cảnh cảng cá / ven biển |
| Tổng tham số | `20,061,489` | `20,057,634` | `20,057,634` | `20,057,634` | Giảm `3,855` tham số ở lớp cuối |
| Cấu hình YAML | - | [v1](../../../configs/train_visdrone_custom.yaml) | [v2](../../../configs/train_visdrone_custom_v2.yaml) | [v3](../../../configs/train_visdrone_custom_v3.yaml) | - |
| Dữ liệu train | VisDrone đường phố | `292` ảnh | `292` ảnh | **`418` ảnh** (`+66` `ignore`) | Thêm đoạn cầu cảng & hard-negative xe lu đỏ |
| Lặp lớp hiếm (`oversampling`) | Không | Tự động (`≤3×`) | `bicycle 4×`, `car 3×` | **`bicycle 2×`, `car 2×`** | Hạ về `2×` ở `v3` để hết overfit `bicycle` |
| `optimizer` | `SGD` | `AdamW` | `AdamW` | `AdamW` | Ổn định hơn khi fine-tune tập nhỏ |
| `lr0` / `warmup_epochs` / `bias_lr` | `0.01` / `3` / `0.10` | `0.001` / `3` / `0.05` | `0.0004` / `5` / `0.03` | `0.0004` / `5` / `0.03` | Giảm `lr0` 25× để không phá đặc trưng gốc |
| `weight_decay` | `0.0005` | `0.0005` | `0.001` | `0.001` | Chống overfit trên 418 ảnh |
| `batch` / `nbs` | `8` / `64` | `2` / `32` | `2` / `64` | `2` / `64` | Vừa VRAM 6 GB nhưng giữ batch tích lũy `64` |
| Loss (`box` / `cls` / `dfl`) | `7.5` / `0.5` / `1.5` | `7.5` / `0.75` / `1.5` | `7.5` / `1.0` / `1.5` | `7.5` / `1.0` / `1.5` | Tăng `cls` 2× để học tốt lớp `boat` |
| `erasing` | `0.4` | `0.0` | `0.0` | `0.0` | Tắt hẳn để không xóa mất vật nhỏ `<32px` |
| `copy_paste` / `mixup` | `0.0` / `0.0` | `0.15` / `0.05` | `0.25` / `0.10` | `0.20` / `0.10` | Tăng đa dạng vật nhỏ & giảm học vẹt nền |
| `degrees` / `scale` / `translate` | `0°` / `0.3` / `0.10` | `0°` / `0.5` / `0.10` | `3°` / `0.5` / `0.12` | `3°` / `0.5` / `0.12` | Mô phỏng góc nghiêng & độ cao UAV |
| `close_mosaic` / `epochs` / `patience` | `10` / `100` / `25` | `10` / `50` / `15` | `15` / `60` / `25` | `15` / `60` / `25` | Kéo dài đoạn tắt mosaic để siết khung |
| Ngưỡng chạy thực tế (`conf`) | `0.25` | `0.25` | `0.25` | **`0.35`** | Giảm `32%` báo giả nền |

- **Thiết lập chấm điểm chung (`eval_custom_detector.py`):** `imgsz=1280`, điểm làm việc `conf ≥ 0.25` (`mAP@50` tại `conf ≥ 0.001`), `nms_iou=0.45`, `max_det=500`, `IoU=0.50`, GPU `RTX 3060 Laptop` (FP16).
- **Ánh xạ lớp cho 2 Baseline:**
  - `yolo11m_visdrone`: `{0,1 → person, 2 → bicycle, 3 → car, 5 → truck, 9 → motorbike}` (bỏ lớp ngoài 6 lớp; không có `boat`).
  - `yolo11s_coco`: `{0 → person, 8 → boat, 3 → motorbike, 1 → bicycle, 7 → truck, 2 → car}`.
- **File kết quả:**
  - Baseline: [baseline_visdrone](../../../outputs/eval/baseline_visdrone/summary.json) | [baseline_coco](../../../outputs/eval/baseline_coco/summary.json)
  - `v1` & `v2`: [v1_val60](../../../outputs/eval/v1_val60/summary.json) | [v2_val60](../../../outputs/eval/v2_val60/summary.json) | [v2_pier15](../../../outputs/eval/v2_pier15/summary.json)
  - `v3_al508`: [v3_val60](../../../outputs/eval/v3_val60/summary.json) | [v3_pier15](../../../outputs/eval/v3_pier15/summary.json) | [v3_val75](../../../outputs/eval/v3_val75/summary.json) | báo cáo trực quan `75` ảnh [summary.md](../../../outputs/eval/v3_gt_vs_pred_val75/summary.md) ([per_frame.csv](../../../outputs/eval/v3_gt_vs_pred_val75/per_frame.csv))

---

## 2. Kết quả tổng hợp

### 2.1 Trên `60` ảnh chuẩn `bootstrap_v1_val.txt` (`3,922` GT, `51.99%` vật nhỏ `<32×32 px`)

| Chỉ số (`conf ≥ 0.25`, `IoU ≥ 0.50`) | Baseline 1 (`visdrone`) | Baseline 2 (`coco`) | `v1` (Ep 7) | `v2_tuned` (Ep 18) | `v3_al508` (Ep 7) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| GT / Dự đoán | `3,922` / `1,347` | `3,922` / `1,041` | `3,922` / `3,497` | `3,922` / `3,404` | `3,922` / `3,893` |
| Lệch đếm TB/ảnh (MAE) | `42.92` | `48.02` | `9.08` | `10.13` | **`3.15`** |
| TP | `1,088` | `695` | `2,677` | `2,740` | **`2,778`** |
| FP (`BG/LOC/CLS/DUP`) | `259` | `346` | `820` | **`664`** | `1,115` (`754` @0.35) |
| FN (`S/M/L`) | `2,834` | `3,227` | `1,245` | `1,182` | **`1,144`** (`863/267/14`) |
| Precision | `0.8077` | `0.6676` | `0.7655` | **`0.8049`** | `0.7136` (`0.7768` @0.35) |
| Recall | `0.2774` | `0.1772` | `0.6826` | `0.6986` | **`0.7083`** |
| F1 | `0.4130` | `0.2801` | `0.7217` | **`0.7480`** | `0.7109` (`0.7189` @0.35) |
| **mAP@50 (6 lớp)** | `0.3922` | `0.2659` | `0.8059` | `0.7562` | **`0.8171`** |
| Small Recall (`<32×32 px`) | `30.90%` | `6.38%` | `56.99%` | `55.81%` | **`57.68%`** |
| Tốc độ (`FPS_det`) | `31.7` | `54.2` | `41.4` | `37.0` | **`44.2`** (`22.6 ms`/ảnh) |

### 2.2 Trên `15` ảnh cuối cầu cảng (`pier_end_holdout15`, `685` GT)

Đây là đoạn `v2_tuned` bị yếu nhất (bỏ sót nhiều thuyền đậu sát nhau, sót người cuối bến và nhận nhầm xe lu đỏ thành `boat 0.77`):

| Chỉ số (`conf ≥ 0.25`, `IoU ≥ 0.50`) | `v2_tuned` | **`v3_al508`** | Thay đổi |
| :--- | :---: | :---: | :--- |
| TP / FP / FN | `407` / `36` / `278` | **`572`** / `114` / **`113`** | `+165` TP, giảm `59.4%` FN |
| FN vật lớn (`≥96×96 px`, chủ yếu thuyền) | `82` | **`25`** | giảm `69.5%` |
| Precision / Recall / F1 | `0.9187` / `0.5942` / `0.7216` | `0.8338` / **`0.8350`** / **`0.8344`** | Recall `+24.1%`, F1 `+11.3%` |
| Small Recall (`<32×32 px`) | `46.27%` | **`72.64%`** | `+26.4%` |
| `boat` (`192` GT) - R / F1 / AP@50 | `27.1%` / `0.377` / `0.3328` | **`77.1%` / `0.771` / `0.8063`** | AP@50 `+47.35%` |
| `person` (`150` GT) - R / F1 / AP@50 | `58.7%` / `0.730` / `0.7489` | **`72.0%` / `0.783` / `0.7581`** | Recall `+13.3%` |
| `motorbike` (`326` GT) - R / F1 / AP@50 | `78.2%` / `0.876` / `0.9274` | **`92.6%` / `0.890` / `0.9520`** | Recall `+14.4%` |
| `truck` (`15` GT) - R / F1 / AP@50 | `73.3%` / `0.846` / `0.7988` | **`93.3%` / `0.933` / `0.9333`** | AP@50 `+13.5%` |
| Báo nhầm xe lu đỏ (`ignore`) → `boat` | Có (`0.77`) | **`0`** | Không còn báo nhầm |

---

## 3. Chi tiết từng lớp trên `bootstrap_v1_val` (`60` ảnh)

*(`AP@50` đo tại `conf ≥ 0.001`; `TP/FP/FN/P/R/F1` đo tại `conf ≥ 0.25`.)*

### 3.1 Baseline 1 - `yolo11m_visdrone.pt`

| Lớp | GT | TP | FP | FN | Precision | Recall | F1 | AP@50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `person` | `1,770` | `786` | `209` | `984` | `0.7899` | `0.4441` | `0.5685` | `0.5716` |
| `boat` | `971` | `0` | `0` | `971` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `motorbike` | `1,040` | `265` | `35` | `775` | `0.8833` | `0.2548` | `0.3955` | `0.5165` |
| `bicycle` | `7` | `5` | `12` | `2` | `0.2941` | `0.7143` | `0.4167` | `0.4127` |
| `truck` | `92` | `8` | `1` | `84` | `0.8889` | `0.0870` | `0.1584` | `0.0870` |
| `car` | `42` | `24` | `2` | `18` | `0.9231` | `0.5714` | `0.7059` | `0.7656` |

*Nhầm lớp (`27` ca):* `bicycle → motorbike` (`11`), `motorbike → person` (`8`), `person → motorbike` (`6`), `motorbike → bicycle` (`2`).

### 3.2 Baseline 2 - `yolo11s_coco.pt`

| Lớp | GT | TP | FP | FN | Precision | Recall | F1 | AP@50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `person` | `1,770` | `255` | `20` | `1,515` | `0.9273` | `0.1441` | `0.2494` | `0.4188` |
| `boat` | `971` | `398` | `293` | `573` | `0.5760` | `0.4099` | `0.4789` | `0.4030` |
| `motorbike` | `1,040` | `26` | `3` | `1,014` | `0.8966` | `0.0250` | `0.0486` | `0.2076` |
| `bicycle` | `7` | `0` | `0` | `7` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `truck` | `92` | `2` | `14` | `90` | `0.1250` | `0.0217` | `0.0370` | `0.0239` |
| `car` | `42` | `14` | `16` | `28` | `0.4667` | `0.3333` | `0.3889` | `0.5420` |

### 3.3 Fine-tune `v1` (`weights/finetuned/v1/weights/best.pt`)

| Lớp | GT | TP | FP | FN | Precision | Recall | F1 | AP@50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `person` | `1,770` | `1,044` | `494` | `726` | `0.6788` | `0.5898` | `0.6312` | `0.6283` |
| `boat` | `971` | `843` | `101` | `128` | `0.8930` | `0.8682` | `0.8804` | `0.8659` |
| `motorbike` | `1,040` | `652` | `192` | `388` | `0.7725` | `0.6269` | `0.6921` | `0.6976` |
| `bicycle` | `7` | `4` | `0` | `3` | `1.0000` | `0.5714` | `0.7273` | `0.6435` |
| `truck` | `92` | `92` | `31` | `0` | `0.7480` | `1.0000` | `0.8558` | `1.0000` |
| `car` | `42` | `42` | `2` | `0` | `0.9545` | `1.0000` | `0.9767` | `1.0000` |

*Nhầm lớp (`46` ca):* `motorbike → person` (`30`), `person → motorbike` (`11`), `motorbike → bicycle` (`5`).

### 3.4 Fine-tune `v2_tuned` (`weights/finetuned/v2_tuned/weights/best.pt`)

| Lớp | GT | TP | FP | FN | Precision | Recall | F1 | AP@50 | So với `v1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `person` | `1,770` | `1,010` | `371` | `760` | `0.7314` | `0.5706` | `0.6411` | `0.6442` | FP giảm `123` |
| `boat` | `971` | `856` | `91` | `115` | `0.9039` | `0.8816` | `0.8926` | `0.8842` | AP@50 `+1.83%` |
| `motorbike` | `1,040` | `739` | `200` | `301` | `0.7870` | `0.7106` | `0.7468` | `0.7711` | AP@50 `+7.35%` |
| `bicycle` | `7` | `1` | `0` | `6` | `1.0000` | `0.1429` | `0.2500` | `0.2381` | Tụt do lặp `4×` quá mạnh |
| `truck` | `92` | `92` | `2` | `0` | `0.9787` | `1.0000` | `0.9892` | `0.9994` | FP giảm `31 → 2` |
| `car` | `42` | `42` | `0` | `0` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | Đúng `42/42` |

*Nhầm lớp (`61` ca):* `motorbike → person` (`52`), `motorbike → bicycle` (`7`), `person → motorbike` (`2`).

### 3.5 Fine-tune `v3_al508` (`weights/finetuned/v3_al508/weights/best.pt`)

| Lớp | GT | TP | FP | FN | Precision | Recall | F1 | AP@50 | So với `v2_tuned` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `person` | `1,770` | `1,097` | `717` | `673` | `0.6047` | `0.6198` | `0.6122` | `0.6349` | `+87` TP (`P = 0.690` @0.35) |
| `boat` | `971` | `818` | `140` | `153` | `0.8539` | `0.8424` | `0.8481` | `0.8384` | Tăng mạnh ở cuối bến (`0.333 → 0.806`) |
| `motorbike` | `1,040` | `725` | `251` | `315` | `0.7428` | `0.6971` | `0.7192` | `0.7392` | Tăng mạnh ở cuối bến (`0.9520`) |
| `bicycle` | `7` | `5` | `0` | `2` | `1.0000` | `0.7143` | `0.8333` | `0.7143` | Khôi phục từ `0.2381 → 0.7143` |
| `truck` | `92` | `92` | `6` | `0` | `0.9388` | `1.0000` | `0.9684` | `0.9999` | Đúng `92/92` (`P = 0.958` @0.35) |
| `car` | `42` | `41` | `1` | `1` | `0.9762` | `0.9762` | `0.9762` | `0.9762` | Bắt thêm xe đỏ cuối video |

*Nhầm lớp (`49` ca):* `motorbike → person` (`34`), `person → motorbike` (`8`), `motorbike → bicycle` (`6`), `boat → motorbike` (`1`).

---

## 4. Nhận xét rút ra & bước tiếp theo

1. **Khởi tạo từ VisDrone tốt hơn rõ so với COCO cho ảnh UAV:** bản COCO chỉ đạt `Small Recall = 6.38%`, còn khởi tạo từ `yolo11m_visdrone` giữ được độ nhạy vật nhỏ (`57.68%` trên `val60`, `72.64%` ở cuối cầu cảng) và học tốt thêm lớp `boat`.
2. **Tác dụng của vòng `v3_al508`:**
   - Mở rộng lên `418` ảnh train + `66` `ignore` giúp `boat AP@50` ở cuối cầu cảng tăng từ `0.3328 → 0.8063`, `FN` giảm `59.4%` và hết báo nhầm xe lu đỏ.
   - Hạ lặp lớp hiếm `4× → 2×` kéo `bicycle AP@50` từ `0.2381 → 0.7143`, đưa `mAP@50` 6 lớp lên `0.8171`.
   - Khi chạy thực tế hoặc Tracking, dùng ngưỡng **`conf = 0.35`** (Precision tăng `0.7136 → 0.7768`, FP giảm `1,115 → 754`).
3. **Bước kế tiếp:**
   - Xuất nhãn `val/` (`81` ảnh từ 4 video độc lập đang kiểm định xong trên CVAT) và gán nhãn `test/` (`151` ảnh từ 4 video độc lập) để chấm lại toàn bộ bảng trên mà không bị rò rỉ bối cảnh.
   - Tích hợp `v3_al508` vào **BoT-SORT (CMC)** và **ByteTrack** để đo `HOTA`, `MOTA`, `IDF1`, `IDSW`.

---

## 5. Lệnh chạy lại đánh giá

```powershell
python tools/eval_custom_detector.py --weights weights/pretrained/yolo11m_visdrone.pt --class-map visdrone --source data/processed/visdrone_custom/train_splits/bootstrap_v1_val.txt --imgsz 1280 --half --output-dir outputs/eval/baseline_visdrone
python tools/eval_custom_detector.py --weights weights/pretrained/yolo11s_coco.pt --class-map coco --source data/processed/visdrone_custom/train_splits/bootstrap_v1_val.txt --imgsz 1280 --half --output-dir outputs/eval/baseline_coco
python tools/eval_custom_detector.py --weights weights/finetuned/v1/weights/best.pt --class-map custom --source data/processed/visdrone_custom/train_splits/bootstrap_v1_val.txt --imgsz 1280 --half --output-dir outputs/eval/v1_val60
python tools/eval_custom_detector.py --weights weights/finetuned/v2_tuned/weights/best.pt --class-map custom --source data/processed/visdrone_custom/train_splits/bootstrap_v1_val.txt --imgsz 1280 --half --output-dir outputs/eval/v2_val60
python tools/eval_custom_detector.py --weights weights/finetuned/v2_tuned/weights/best.pt --class-map custom --source data/processed/visdrone_custom/train_splits/bootstrap_v3_val_test.txt --imgsz 1280 --half --output-dir outputs/eval/v2_pier15
python tools/eval_custom_detector.py --weights weights/finetuned/v3_al508/weights/best.pt --class-map custom --source data/processed/visdrone_custom/train_splits/bootstrap_v1_val.txt --imgsz 1280 --half --output-dir outputs/eval/v3_val60
python tools/eval_custom_detector.py --weights weights/finetuned/v3_al508/weights/best.pt --class-map custom --source data/processed/visdrone_custom/train_splits/bootstrap_v3_val_test.txt --imgsz 1280 --half --output-dir outputs/eval/v3_pier15
python tools/eval_custom_detector.py --weights weights/finetuned/v3_al508/weights/best.pt --class-map custom --source data/processed/visdrone_custom/train_splits/bootstrap_v3_val.txt --imgsz 1280 --conf 0.35 --half --save-vis --output-dir outputs/eval/v3_gt_vs_pred_val75
```
