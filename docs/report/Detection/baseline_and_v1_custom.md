# Báo cáo Đánh giá Mốc Baseline 6 Lớp & Đối chiếu Các Vòng Fine-tune (`v1` → `v2_tuned` → `v3_al508`) trên `visdrone_custom`

Báo cáo tổng hợp đầy đủ kết quả chấm điểm định lượng **2 mốc Baseline pretrained** (`yolo11m_visdrone.pt`, `yolo11s_coco.pt`) và đối chiếu trực tiếp với **3 vòng huấn luyện Fine-tune Detection (`v1`, `v2_tuned` và `v3_al508`, YOLO11m 6 lớp)** trên cùng bộ thước đo chuẩn [experiment_protocol_and_metrics.md](../experiment_protocol_and_metrics.md).

> **Lưu ý học thuật về tập kiểm định nội bộ (`val_v1`, `pier_end_holdout15`):** Bộ `val_v1` (`60` khung hình, `3,922` đối tượng GT) và bộ cuối cầu cảng `pier_end_holdout15` (`15` khung hình `test[70..84]`, `685` đối tượng GT) được tách theo các khối liền mạch có vùng đệm `3` frame từ cùng video `visdrone_custom.mp4` nhằm đo hội tụ và so sánh công bằng `Baseline → v1 → v2_tuned → v3_al508` trong giai đoạn xây dựng mô hình (*bootstrap / Active Learning*). Các con số này **chưa phải kết quả đánh giá cuối chống Data Leakage** — khi có video UAV độc lập cho `Val` và `Test`, toàn bộ bảng dưới đây sẽ được chấm lại trên video độc lập bằng cùng công cụ [eval_custom_detector.py](../../../tools/eval_custom_detector.py).

---

## 1. Nguồn gốc mô hình gốc, phạm vi thay đổi & cấu hình thực nghiệm

### 1.1 Nguồn gốc mô hình gốc (Trích dẫn chuẩn)
- **Kiến trúc nền tảng:** **YOLO11** (`YOLO11m`, `YOLO11s`) của **Ultralytics** *(Glenn Jocher & Jing Qiu, 2024; https://github.com/ultralytics/ultralytics)* — giữ nguyên kiến trúc xương sống `C3k2 / SPPF / C2PSA` và cổ mạng PAN-FPN 3 tầng `P3/P4/P5` (`strides = [8, 16, 32]`), không chỉnh sửa mã nguồn lõi thư viện `ultralytics`.
- **Trọng số khởi tạo chính (`weights/pretrained/yolo11m_visdrone.pt`):** Phát hành bởi tác giả **`dronefreak` (Saumya Saksena)** trên HuggingFace (https://huggingface.co/dronefreak/visdrone-yolo11m), huấn luyện từ `yolo11m.pt` trên bộ **VisDrone** (Zhu et al., IEEE TPAMI 2021) với `11` lớp (`100` epoch, `imgsz=1280`, `20,061,489` tham số, **không có lớp `boat`**).
- **Trọng số đối chứng (`weights/pretrained/yolo11s_coco.pt`):** Phát hành chính thức bởi **Ultralytics (`v8.3.0`)** (https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt), huấn luyện trên **MS COCO** (Lin et al., ECCV 2014) gồm `80` lớp (`600` epoch, `imgsz=640`, `9.46M` tham số, **có sẵn `boat`**).

### 1.2 Các thay đổi cụ thể thực hiện trong dự án (bao gồm chi tiết biến đổi trọng số)
1. **Thay đổi đầu ra phân loại (*Detection Head*) & Fine-tune toàn mạng (*Full Fine-tuning*):**
   - **Đổi chiều `6` tensor phân loại cuối `model.23.cv3.{0,1,2}.2.{weight,bias}`** từ `(11, 256, 1, 1)/(11,)` → **`(6, 256, 1, 1)/(6,)`** (`20,061,489 → 20,057,634` tham số, giảm `3,855` tham số) cho 6 lớp UAV ven biển (`person`, `boat`, `motorbike`, `bicycle`, `truck`, `car`) tại [configs/visdrone_custom.yaml](../../../configs/visdrone_custom.yaml) và [tools/train_custom_yolo.py](../../../tools/train_custom_yolo.py).
   - **Chuyển giao & ánh xạ trọng số khởi tạo (`cls_remap = True`):** nạp toàn bộ `537` tensor cùng kích thước từ `yolo11m_visdrone.pt`, tự động kế thừa hàng trọng số cho `3/6` lớp khớp tên (`bicycle`, `truck`, `car`) và khởi tạo mới `3/6` lớp (`person`, `motorbike`, `boat`).
   - **Mở khóa toàn mạng (`freeze = None`, cập nhật `536/537` tensor cùng shape + `6` tensor đổi chiều; chỉ cố định `model.23.dfl.conv.weight` `16` tham số):** đo trực tiếp độ lệch L2 tương đối giữa `yolo11m_visdrone.pt` và `v3_al508/best.pt` cho thấy `Backbone (0–10)` đổi **`20.35%`**, `Neck (11–22)` đổi **`32.85%`**, `Detect Box/DFL (23.cv2)` đổi **`11.42%`**, còn **`Detect Cls (23.cv3)` đổi mạnh nhất `56.43%`** (chi tiết từng tensor xem tại [weights/README.md](../../../weights/README.md)).
2. **Chiến lược dữ liệu & huấn luyện chuyên biệt cho UAV (`v1 → v2_tuned → v3_al508`):** Tách tập theo khối thời gian có vùng đệm (`buffer=3`), nhân bản lớp hiếm có kiểm soát (`_apply_rare_class_oversampling`: giảm về `2×` ở `v3` để trị overfit `bicycle`), mở rộng Active Learning lên `508` khung (`418` train độc nhất + `66` vùng `ignore` làm hard-negative), hạ `lr0` (`0.001 → 0.0004`), tăng `weight_decay` (`0.0005 → 0.001`), tăng `cls` loss (`0.5 → 0.75 → 1.0`), tắt `erasing` để bảo toàn vật thể `<32×32 px`, tăng `copy_paste` + `degrees=3.0` + `close_mosaic=15`.
3. **Hệ thống công cụ tự xây dựng xung quanh mô hình:** Trích xuất khung hình (`extract_custom_frames.py`), tiền gán nhãn cắt lát + nối track CMC + Active Learning (`prelabel_cvat_jobs.py`), lan truyền Homography (`propagate_cvat_tracks.py`), xuất CVAT → YOLO/MOT (`export_cvat_to_yolo.py`), và bộ đánh giá phân rã lỗi UAV (`src/uav_vod/metrics/detection.py`, `eval_custom_detector.py`).

### 1.3 Cấu hình dữ liệu & thông số đánh giá

- **Tập đánh giá:** `data/processed/visdrone_custom/train_splits/bootstrap_v1_val.txt` — **`60` ảnh** (`1920 × 1080`), tổng **`3,922` đối tượng GT** (trung bình `65.37` đối tượng/frame; vật thể nhỏ `< 32×32 px` chiếm `2,039 / 3,922` = **`51.99%`**).
  - Khối 1 (`idx 101..114`, `14` ảnh): đầy đủ cả 6 lớp (`person`, `boat`, `motorbike`, `bicycle`, `truck`, `car`).
  - Khối 2 (`idx 315..360`, `46` ảnh): vùng cầu cảng mật độ cao (`person`, `boat`, `motorbike`).
- **Bảng đối chiếu chi tiết thông số dữ liệu & siêu tham số qua 3 vòng huấn luyện (`v1 → v2_tuned → v3_al508`):**

| Nhóm / Tham số | Vòng 1 (`v1`) | Vòng 2 (`v2_tuned`) | **Vòng 3 (`v3_al508`)** | Lý do thay đổi ở `v3_al508` |
| :--- | :---: | :---: | :---: | :--- |
| **File cấu hình** | [train_visdrone_custom.yaml](../../../configs/train_visdrone_custom.yaml) | [train_visdrone_custom_v2.yaml](../../../configs/train_visdrone_custom_v2.yaml) | **[train_visdrone_custom_v3.yaml](../../../configs/train_visdrone_custom_v3.yaml)** | — |
| **Nguồn dữ liệu gộp (`source_splits`)** | Chỉ `train` (`361` ảnh) | Chỉ `train` (`361` ảnh) | **`train (361) + val (47) + test (100)` = `508` ảnh** | Active Learning phủ toàn bộ video gồm cụm thuyền & người cuối cầu cảng |
| **Số ảnh Train độc nhất** | `292` (`9` buffer loại) | `292` (`9` buffer loại) | **`418` (+43.2%)** (`15` buffer loại) | Bổ sung góc cận cầu cảng, thuyền neo song song, ô tô đỏ |
| **Vùng `ignore` (hard-negative)** | `7` box | `7` box | **`66` box** (`38` trong train + `15` trong val) | Đưa xe lu đỏ vào nền âm để loại bỏ báo giả `boat 0.77` |
| **Tập kiểm định (`val`)** | `60` ảnh (`val_v1`) | `60` ảnh (`val_v1`) | **`75` ảnh** (`60` ảnh `val_v1` giữ nguyên + `15` ảnh `test[70..84]`) | Vừa so sánh công bằng với `v1/v2`, vừa chấm vùng cuối cầu cảng |
| **Nhân bản lớp hiếm (`max_repeat`)** | `3` (tự động) | `4` (`bicycle: 4×`, `car: 3×`) | **`2` (`bicycle: 2×`, `car: 2×`)** | **Sửa lỗi overfit `bicycle`** (`4×` trên 2 xe đạp khiến `v2` tụt `0.644 → 0.238`) |
| **Lượt ảnh / epoch sau cân bằng** | `394` | `545` | **`547`** (`289` mức `1×`, `129` mức `2×`) | Giữ nguyên nhịp hội tụ ~1 phút/epoch trên RTX 3060 6GB |
| **Khởi tạo trọng số (`model`)** | `yolo11m_visdrone.pt` | `yolo11m_visdrone.pt` | **`yolo11m_visdrone.pt`** *(train sạch từ gốc)* | Không kế thừa đầu `bicycle` bị quá khớp của `v2_tuned` |
| **`imgsz` / `batch` / `nbs`** | `1280` / `2` / `32` | `1280` / `2` / `64` | **`1280` / `2` / `64`** *(giữ từ `v2`)* | Giữ batch tích lũy `64` chống nhiễu gradient |
| **`epochs` / `patience`** | `50` / `15` | `60` / `25` | **`60` / `25`** *(giữ từ `v2`)* | Cho phép hội tụ dài hơn, dừng sớm tự động ở Ep 32 (`best` Ep 7) |
| **`optimizer` / `lr0` / `lrf`** | `AdamW` / `0.001` / `0.01` | `AdamW` / `0.0004` / `0.01` | **`AdamW` / `0.0004` / `0.01`** *(giữ từ `v2`)* | Giữ tốc độ học thấp đã chứng minh chống overfit tốt ở `v2` |
| **`weight_decay` / `warmup_epochs` / `warmup_bias_lr`** | `0.0005` / `3.0` / `0.05` | `0.001` / `5.0` / `0.03` | **`0.001` / `5.0` / `0.03`** *(giữ từ `v2`)* | Điều chuẩn mạnh + khởi động mượt 5 epoch |
| **Trọng số hàm mất mát (`box` / `cls` / `dfl`)** | `7.5` / `0.75` / `1.5` | `7.5` / `1.0` / `1.5` | **`7.5` / `1.0` / `1.5`** *(giữ từ `v2`)* | Giữ nhấn mạnh phân loại (`cls = 1.0`) giảm nhầm lớp |
| **`mosaic` / `close_mosaic` / `mixup`** | `1.0` / `10` / `0.05` | `1.0` / `15` / `0.10` | **`1.0` / `15` / `0.10`** *(giữ từ `v2`)* | Giữ 15 epoch cuối tắt mosaic để siết chặt độ khít khung |
| **`copy_paste`** | `0.15` | `0.25` | **`0.20`** *(hạ nhẹ từ `0.25`)* | Dữ liệu thực đã tăng `+43.2%`, giảm dán nhân tạo để tránh trùng lấn ở cầu cảng đông thuyền |
| **`translate` / `degrees` / `scale` / `erasing`** | `0.10` / `0.0` / `0.5` / `0.0` | `0.12` / `3.0` / `0.5` / `0.0` | **`0.12` / `3.0` / `0.5` / `0.0`** *(giữ từ `v2`)* | Xoay nhẹ `±3°` hợp góc nghiêng UAV, tắt `erasing` để không che mất vật `< 32 px` |
| **Ngưỡng vận hành khuyến nghị (`conf`)** | `0.25` | `0.25` | **`0.35`** *(khi kiểm thử/tracking; vẫn chấm `0.25` để so ngang)* | Cắt `32%` báo giả nền (`P` trên `val_v1`: `0.714 → 0.777`; `pier15`: `0.834 → 0.866`) |
- **Tham số đánh giá thống nhất (`eval_custom_detector.py`):** `imgsz = 1280`, điểm làm việc `conf ≥ 0.25`, chuẩn `mAP@50` tại `conf ≥ 0.001`, `nms_iou = 0.45`, `max_det = 500`, `eval_iou = 0.50`, phần cứng `NVIDIA GeForce RTX 3060 Laptop GPU` (FP16).
- **Ánh xạ lớp công bằng cho 2 Baseline:**
  - `yolo11m_visdrone.pt`: `{0,1 → person, 2 → bicycle, 3 → car, 5 → truck, 9 → motorbike}` (lọc bỏ các lớp ngoài 6 lớp mục tiêu như `van/tricycle/bus/others`; không có lớp `boat`).
  - `yolo11s_coco.pt`: `{0 → person, 8 → boat, 3 → motorbike, 1 → bicycle, 7 → truck, 2 → car}`.
- **Thư mục lưu kết quả JSON gốc:**
  - Baseline 1 (`yolo11m_visdrone`): [outputs/eval/baseline_yolo11m_visdrone_bootstrap_v1_val/summary.json](../../../outputs/eval/baseline_yolo11m_visdrone_bootstrap_v1_val/summary.json)
  - Baseline 2 (`yolo11s_coco`): [outputs/eval/baseline_yolo11s_coco_bootstrap_v1_val/summary.json](../../../outputs/eval/baseline_yolo11s_coco_bootstrap_v1_val/summary.json)
  - Fine-tune `v1` (`best.pt`): [outputs/eval/yolo11m_visdrone_custom_v1_bootstrap_v1_val/summary.json](../../../outputs/eval/yolo11m_visdrone_custom_v1_bootstrap_v1_val/summary.json)
  - Fine-tune `v2_tuned` (`best.pt`): [outputs/eval/yolo11m_visdrone_custom_v2_tuned_bootstrap_v1_val/summary.json](../../../outputs/eval/yolo11m_visdrone_custom_v2_tuned_bootstrap_v1_val/summary.json) và cuối cầu cảng [v2_tuned_on_pier_end_holdout15/summary.json](../../../outputs/eval/v2_tuned_on_pier_end_holdout15/summary.json)
  - Fine-tune `v3_al508` (`best.pt`): [outputs/eval/v3_al508_bootstrap_v1_val/summary.json](../../../outputs/eval/v3_al508_bootstrap_v1_val/summary.json), [v3_al508_on_pier_end_holdout15/summary.json](../../../outputs/eval/v3_al508_on_pier_end_holdout15/summary.json), [v3_al508_bootstrap_v3_val/summary.json](../../../outputs/eval/v3_al508_bootstrap_v3_val/summary.json)
  - Trọng số & biểu đồ huấn luyện: `outputs/train/yolo11m_visdrone_custom_v1_img1280/`, `outputs/train/yolo11m_visdrone_custom_v2_tuned_img1280/`, `outputs/train/yolo11m_visdrone_custom_v3_al508_img1280/`
  - Video demo theo từng giai đoạn: `train_v2_demo.mp4` (`outputs/yolo11m_v2_tuned_det_img1280_visdrone_custom/`) và `train_v3_demo.mp4` (`outputs/yolo11m_visdrone_custom_v3_al508_img1280_det_img1280_visdrone_custom/`).

---

## 2. Bảng tổng hợp toàn cục

### 2.1 Đối chiếu trên đúng 60 ảnh chuẩn `bootstrap_v1_val.txt` (`3,922` GT)

| Chỉ số (`conf ≥ 0.25`, `IoU ≥ 0.50`) | Baseline 1 (`visdrone`) | Baseline 2 (`coco`) | `v1` (Ep 7) | `v2_tuned` (Ep 18) | `v3_al508` (Ep 7) | Ghi chú `v3_al508` |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **GT Cardinality** | `3,922` | `3,922` | `3,922` | `3,922` | `3,922` | — |
| **Pred Cardinality** | `1,347` | `1,041` | `3,497` | `3,404` | `3,893` | Sát số lượng GT (`MAE 3.15`/fr!) |
| **Cardinality MAE / frame** | `42.92` | `48.02` | `9.08` | `10.13` | **`3.15`** | **Thấp nhất toàn bộ 5 mốc** |
| **TP** | `1,088` | `695` | `2,677` | `2,740` | **`2,778`** | **Kỷ lục mới (`+38` TP so với `v2`)** |
| **FP** (`BG/LOC/CLS/DUP`) | `259` | `346` | `820` | **`664`** | `1,115` (`588/453/49/25`) | Giảm còn `754` tại `conf ≥ 0.35` |
| **FN** (`S/M/L`) | `2,834` | `3,227` | `1,245` | `1,182` | **`1,144`** (`863/267/14`) | **Ít bỏ sót nhất** |
| **Precision** | `0.8077` | `0.6676` | `0.7655` | **`0.8049`** | `0.7136` (`0.7768` @0.35) | Tăng mạnh khi nâng ngưỡng `0.35` |
| **Recall** | `0.2774` | `0.1772` | `0.6826` | `0.6986` | **`0.7083`** | **Kỷ lục mới** |
| **F1-score (toàn cục)** | `0.4130` | `0.2801` | `0.7217` | **`0.7480`** | `0.7109` (`0.7189` @0.35) | `v2` chặt P hơn ở `0.25`, `v3` mạnh R/mAP |
| **mAP@50 (`eval_custom`, 6 lớp)** | `0.3922` | `0.2659` | `0.8059` | `0.7562` | **`0.8171`** | **Kỷ lục mới cả 6 lớp (`+6.09%` vs `v2`)** |
| **Small-Object Recall (`< 32×32 px`)** | `30.90%` | `6.38%` | `56.99%` | `55.81%` | **`57.68%`** | **Kỷ lục mới** |
| **Tốc độ suy luận (`FPS_det`)** | `31.7` | `54.2` | `41.4` | `37.0` | **`44.2`** (`22.62 ms`/fr) | Rất mượt (`> 40 FPS`) |

### 2.2 Đối chiếu vùng cuối cầu cảng (`pier_end_holdout15` — `15` ảnh `test[70..84]`, `685` GT)

Đây chính là vùng mà `v2_tuned` gặp điểm yếu nặng nhất trên video `train_v2_demo.mp4` (thiếu hàng loạt thuyền neo song song sát cầu cảng, bỏ sót người cuối bến và nhận nhầm xe lu đỏ thành `boat 0.77`):

| Chỉ số (`conf ≥ 0.25`, `IoU ≥ 0.50`) | `v2_tuned` (Chưa có AL 508) | **`v3_al508` (Sau AL 508)** | Cải thiện `v2_tuned → v3_al508` |
| :--- | :---: | :---: | :--- |
| **TP / FP / FN** | `407` / `36` / `278` | **`572`** / `114` / **`113`** | **`+165` TP**, **`-165` FN (`-59.4%` bỏ sót)** |
| **FN vật thể lớn (`≥ 96×96 px`, chủ yếu thuyền)** | `82` | **`25`** | **`-57` FN (`-69.5%`)** |
| **Precision / Recall / F1 (toàn cục)** | `0.9187` / `0.5942` / `0.7216` | `0.8338` / **`0.8350`** / **`0.8344`** | **`Recall +24.08%`**, **`F1 +11.28%`** |
| **Small-Object Recall (`< 32×32 px`)** | `46.27%` | **`72.64%`** | **`+26.37%`** |
| **`boat` (`192` GT) — Recall / F1 / AP@50** | `27.1%` / `0.377` / `0.3328` | **`77.1%`** / **`0.7708`** / **`0.8063`** | **`Recall +50.0%`**, **`F1 +39.4%`**, **`AP@50 +47.35%` (×2.42)** |
| **`person` (`150` GT) — Recall / F1 / AP@50** | `58.7%` / `0.730` / `0.7489` | **`72.0%`** / **`0.7826`** / **`0.7581`** | **`Recall +13.3%`**, **`F1 +5.26%`** |
| **`motorbike` (`326` GT) — Recall / F1 / AP@50** | `78.2%` / `0.876` / `0.9274` | **`92.6%`** / **`0.8895`** / **`0.9520`** | **`Recall +14.4%`**, **`AP@50 +2.46%`** |
| **`truck` (`15` GT) — Recall / F1 / AP@50** | `73.3%` / `0.846` / `0.7988` | **`93.3%`** / **`0.9333`** / **`0.9333`** | **`Recall +20.0%`**, **`AP@50 +13.45%`** |
| **Báo giả xe lu đỏ (`ignore`) thành `boat`** | Có (`boat 0.77`) | **Đã loại bỏ 100%** (`0` box trên xe lu đỏ) | Học đúng hard-negative từ nhãn `ignore` |

---

## 3. Phân tích chi tiết từng lớp (`AP@50` tại `conf ≥ 0.001` & `P/R/F1` tại `conf ≥ 0.25`)

### 3.1 Baseline 1 — `yolo11m_visdrone.pt` (Pretrained VisDrone, chưa fine-tune)

| Lớp | GT | TP | FP | FN | Precision | Recall | F1 | AP@50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `person` | `1,770` | `786` | `209` | `984` | `0.7899` | `0.4441` | `0.5685` | `0.5716` |
| **`boat`** | **`971`** | **`0`** | **`0`** | **`971`** | **`0.0000`** | **`0.0000`** | **`0.0000`** | **`0.0000`** |
| `motorbike` | `1,040` | `265` | `35` | `775` | `0.8833` | `0.2548` | `0.3955` | `0.5165` |
| `bicycle` | `7` | `5` | `12` | `2` | `0.2941` | `0.7143` | `0.4167` | `0.4127` |
| `truck` | `92` | `8` | `1` | `84` | `0.8889` | `0.0870` | `0.1584` | `0.0870` |
| `car` | `42` | `24` | `2` | `18` | `0.9231` | `0.5714` | `0.7059` | `0.7656` |

*Top nhầm lớp (`FP_CLS = 27`):* `bicycle → motorbike` (`11`), `motorbike → person` (`8`), `person → motorbike` (`6`), `motorbike → bicycle` (`2`).

### 3.2 Baseline 2 — `yolo11s_coco.pt` (Pretrained COCO 80 lớp, chưa fine-tune)

| Lớp | GT | TP | FP | FN | Precision | Recall | F1 | AP@50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `person` | `1,770` | `255` | `20` | `1,515` | `0.9273` | `0.1441` | `0.2494` | `0.4188` |
| **`boat`** | `971` | `398` | `293` | `573` | `0.5760` | `0.4099` | `0.4789` | `0.4030` |
| `motorbike` | `1,040` | `26` | `3` | `1,014` | `0.8966` | `0.0250` | `0.0486` | `0.2076` |
| `bicycle` | `7` | `0` | `0` | `7` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `truck` | `92` | `2` | `14` | `90` | `0.1250` | `0.0217` | `0.0370` | `0.0239` |
| `car` | `42` | `14` | `16` | `28` | `0.4667` | `0.3333` | `0.3889` | `0.5420` |

### 3.3 Fine-tune `v1` — `outputs/train/yolo11m_visdrone_custom_v1_img1280/weights/best.pt`

| Lớp | GT | TP | FP | FN | Precision | Recall | F1 | **AP@50** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `person` | `1,770` | `1,044` | `494` | `726` | `0.6788` | `0.5898` | `0.6312` | **`0.6283`** |
| **`boat`** | **`971`** | **`843`** | `101` | `128` | **`0.8930`** | **`0.8682`** | **`0.8804`** | **`0.8659`** |
| `motorbike` | `1,040` | `652` | `192` | `388` | `0.7725` | `0.6269` | `0.6921` | **`0.6976`** |
| `bicycle` | `7` | `4` | `0` | `3` | `1.0000` | `0.5714` | `0.7273` | **`0.6435`** |
| `truck` | `92` | `92` | `31` | `0` | `0.7480` | `1.0000` | `0.8558` | **`1.0000`** |
| `car` | `42` | `42` | `2` | `0` | `0.9545` | `1.0000` | `0.9767` | **`1.0000`** |

*Top nhầm lớp (`FP_CLS = 46`):* `motorbike → person` (`30`, chủ yếu ở vùng người ngồi sát trên xe máy tại cầu cảng), `person → motorbike` (`11`), `motorbike → bicycle` (`5`).

### 3.4 Fine-tune `v2_tuned` — `outputs/train/yolo11m_visdrone_custom_v2_tuned_img1280/weights/best.pt`

| Lớp | GT | TP | FP | FN | Precision | Recall | **F1** | **AP@50** | So với `v1` (`AP@50` / `F1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `person` | `1,770` | `1,010` | `371` | `760` | `0.7314` | `0.5706` | **`0.6411`** | **`0.6442`** | `+1.59%` / `+0.99%` (`FP -123`) |
| **`boat`** | `971` | **`856`** | `91` | `115` | **`0.9039`** | **`0.8816`** | **`0.8926`** | **`0.8842`** | **`+1.83%`** / `+1.22%` |
| **`motorbike`** | `1,040` | **`739`** | `200` | `301` | **`0.7870`** | **`0.7106`** | **`0.7468`** | **`0.7711`** | **`+7.35%`** / **`+5.47%`** |
| `bicycle` | `7` | `1` | `0` | `6` | `1.0000` | `0.1429` | `0.2500` | `0.2381` | Giảm do overfit `4×` trên 2 xe đạp |
| **`truck`** | `92` | `92` | **`2`** | `0` | **`0.9787`** | `1.0000` | **`0.9892`** | **`0.9994`** | `F1 +13.34%` (`FP: 31 → 2`) |
| **`car`** | `42` | `42` | **`0`** | `0` | **`1.0000`** | `1.0000` | **`1.0000`** | **`1.0000`** | `F1 +2.33%` (hoàn hảo `42/42`) |

*Top nhầm lớp (`FP_CLS = 61`):* `motorbike → person` (`52`), `motorbike → bicycle` (`7`), `person → motorbike` (`2`).

### 3.5 Fine-tune `v3_al508` — `outputs/train/yolo11m_visdrone_custom_v3_al508_img1280/weights/best.pt` (trên `bootstrap_v1_val`, `60` ảnh)

| Lớp | GT | TP | FP | FN | Precision | Recall | F1 | **AP@50** | Ghi chú so với `v2_tuned` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `person` | `1,770` | **`1,097`** | `717` | **`673`** | `0.6047` | **`0.6198`** | `0.6122` | `0.6349` | **`+87` TP (`R +4.92%`)**; tại `conf ≥ 0.35`: `P = 0.690` |
| `boat` | `971` | `818` | `140` | `153` | `0.8539` | `0.8424` | `0.8481` | `0.8384` | Đổi lại tăng đột biến ở cuối cầu cảng (`0.333 → 0.806`) |
| `motorbike` | `1,040` | `725` | `251` | `315` | `0.7428` | `0.6971` | `0.7192` | `0.7392` | Ổn định; tăng mạnh ở cuối cầu cảng (`0.9520`) |
| **`bicycle`** | `7` | **`5`** | **`0`** | **`2`** | **`1.0000`** | **`0.7143`** | **`0.8333`** | **`0.7143`** | **Phục hồi ngoạn mục (`0.2381 → 0.7143`, `0` FP)** |
| **`truck`** | `92` | **`92`** | `6` | **`0`** | `0.9388` | **`1.0000`** | `0.9684` | **`0.9999`** | Hoàn hảo `92/92` (`P = 0.958` @ `conf ≥ 0.35`) |
| **`car`** | `42` | `41` | `1` | `1` | `0.9762` | `0.9762` | `0.9762` | `0.9762` | Bắt chuẩn thêm cả xe sedan đỏ cuối video (`0.91–0.94`) |

*Top nhầm lớp (`FP_CLS = 49`):* `motorbike → person` (`34`), `person → motorbike` (`8`), `motorbike → bicycle` (`6`), `boat → motorbike` (`1`).

---

## 4. Chẩn đoán lỗi & Kết luận thực nghiệm sau 3 vòng (`v1` → `v2_tuned` → `v3_al508`)

1. **Khẳng định hiệu quả Transfer Learning từ `yolo11m_visdrone.pt`:**
   - So với `yolo11s_coco.pt` (`SmallRec = 6.38%`), khởi tạo từ `yolo11m_visdrone.pt` giữ được độ nhạy vượt trội với vật thể nhỏ UAV (`SmallRec = 57.68%` trên `v1_val`, `72.64%` trên cuối cầu cảng) đồng thời học mới rất tốt lớp **`boat`**.
2. **Hiệu quả đột phá của Active Learning 508 khung hình ở Vòng 3 (`v3_al508`):**
   - **Giải quyết triệt để điểm yếu cuối cầu cảng:** Trên `15` khung hình holdout cuối cầu cảng (`test[70..84]`), `boat AP@50` tăng vọt **2.42×** (`0.3328 → 0.8063`), `boat Recall` tăng **`+50.0%`** (`27.1% → 77.1%`), `SmallRec` tăng **`+26.37%`** (`46.27% → 72.64%`), `F1` toàn cục tăng **`+11.28%`** (`0.7216 → 0.8344`), và **loại bỏ 100% báo giả xe lu đỏ thành thuyền**.
   - **Phục hồi lớp siêu hiếm `bicycle`:** Giảm nhân bản từ `4×` xuống `2×` giúp `bicycle AP@50` trên `bootstrap_v1_val` tăng từ `0.2381` lên kỷ lục mới **`0.7143`** (`5/7` đúng, `0` FP), đẩy `mAP@50` toàn bộ 6 lớp lên đỉnh cao nhất **`0.8171`**.
   - **Điểm cần lưu ý ở điểm vận hành (`conf`):** Do `v3_al508` đạt đỉnh sớm tại Epoch 7 (`val/mAP50-95 = 0.5259`), ở ngưỡng mặc định `conf = 0.25` mô hình ưu tiên độ phủ (`Recall` cao, còn một ít báo giả nền góc mái tôn trái khung hình ở `t = 180s`). Khi chuyển sang giai đoạn **Tracking (`BoT-SORT`/`ByteTrack`)** hoặc triển khai thực tế, khuyến nghị đặt ngưỡng `conf = 0.30–0.35` (tăng Precision trên `val_v1` từ `0.7136 → 0.7768`, giảm mạnh `FP` từ `1,115 → 754`).
3. **Bước bắt buộc tiếp theo trước khi chốt báo cáo cuối:**
   - **Chống Data Leakage:** Bổ sung **≥ 1–2 video UAV độc lập** cho `Val` và `Test` (dùng `v3_al508/weights/best.pt` chạy `prelabel_cvat_jobs.py --custom-weights` để dán nhanh), sau đó chấm lại toàn bộ bảng Baseline ↔ `v1/v2/v3` trên video độc lập.
   - **Chuyển sang giai đoạn Multi-Object Tracking:** Tích hợp `v3_al508/weights/best.pt` vào bộ theo vết **BoT-SORT (CMC)** / **ByteTrack** trên `visdrone_custom.mp4` và chấm bộ chỉ số MOT (`HOTA`, `MOTA`, `IDF1`, `IDSW`) từ file `gt/gt.txt` đã xuất sẵn.

---

## 5. Lệnh tái lập toàn bộ đánh giá

```powershell
# Baseline 1: yolo11m_visdrone.pt
python tools/eval_custom_detector.py --weights weights/pretrained/yolo11m_visdrone.pt --class-map visdrone --source data/processed/visdrone_custom/train_splits/bootstrap_v1_val.txt --imgsz 1280 --half --output-dir outputs/eval/baseline_yolo11m_visdrone_bootstrap_v1_val

# Baseline 2: yolo11s_coco.pt
python tools/eval_custom_detector.py --weights weights/pretrained/yolo11s_coco.pt --class-map coco --source data/processed/visdrone_custom/train_splits/bootstrap_v1_val.txt --imgsz 1280 --half --output-dir outputs/eval/baseline_yolo11s_coco_bootstrap_v1_val

# Fine-tune v1: best.pt
python tools/eval_custom_detector.py --weights outputs/train/yolo11m_visdrone_custom_v1_img1280/weights/best.pt --class-map custom --source data/processed/visdrone_custom/train_splits/bootstrap_v1_val.txt --imgsz 1280 --half --output-dir outputs/eval/yolo11m_visdrone_custom_v1_bootstrap_v1_val

# Fine-tune v2_tuned: best.pt (val_v1 & pier_end_holdout15)
python tools/eval_custom_detector.py --weights outputs/train/yolo11m_visdrone_custom_v2_tuned_img1280/weights/best.pt --class-map custom --source data/processed/visdrone_custom/train_splits/bootstrap_v1_val.txt --imgsz 1280 --half --output-dir outputs/eval/yolo11m_visdrone_custom_v2_tuned_bootstrap_v1_val
python tools/eval_custom_detector.py --weights outputs/train/yolo11m_visdrone_custom_v2_tuned_img1280/weights/best.pt --class-map custom --source data/processed/visdrone_custom/train_splits/bootstrap_v3_val_test.txt --imgsz 1280 --half --output-dir outputs/eval/v2_tuned_on_pier_end_holdout15

# Fine-tune v3_al508: best.pt (val_v1, pier_end_holdout15 & val_v3)
python tools/eval_custom_detector.py --weights outputs/train/yolo11m_visdrone_custom_v3_al508_img1280/weights/best.pt --class-map custom --source data/processed/visdrone_custom/train_splits/bootstrap_v1_val.txt --imgsz 1280 --half --output-dir outputs/eval/v3_al508_bootstrap_v1_val
python tools/eval_custom_detector.py --weights outputs/train/yolo11m_visdrone_custom_v3_al508_img1280/weights/best.pt --class-map custom --source data/processed/visdrone_custom/train_splits/bootstrap_v3_val_test.txt --imgsz 1280 --half --output-dir outputs/eval/v3_al508_on_pier_end_holdout15
python tools/eval_custom_detector.py --weights outputs/train/yolo11m_visdrone_custom_v3_al508_img1280/weights/best.pt --class-map custom --source data/processed/visdrone_custom/train_splits/bootstrap_v3_val.txt --imgsz 1280 --half --output-dir outputs/eval/v3_al508_bootstrap_v3_val
```
