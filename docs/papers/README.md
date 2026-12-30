# Tổng hợp Chỉ số & Tham số từ 18 Bài báo (`docs/papers/`)

Bảng tra nhanh các thước đo và kỹ thuật chính trích từ 18 bài báo (`Detection/` `01`–`11` và `Tracking/` `12`–`18`).

- Danh mục 18 bài + link arXiv: [references.md](references.md)
- Tóm tắt từng bài + công thức: [papers_summary.md](papers_summary.md)
- Quy ước gán nhãn & dữ liệu dự án: [labeling_guidelines_custom.md](../report/Detection/labeling_guidelines_custom.md) · [visdrone_custom.yaml](../../configs/visdrone_custom.yaml)
- Quy ước chia tập & bộ chỉ số: [experiment_protocol_and_metrics.md](../report/experiment_protocol_and_metrics.md)
- Chuyên đề & kết quả: [Kalman Filter & MOT](../report/Tracking/kalman_filter_and_mot.md) · [Baseline & Fine-tune `v1 → v3`](../report/Detection/baseline_and_v1_custom.md) · [Baseline 4K tham chiếu](../report/Detection/baseline_yolo11m_4k.md)

---

## 1. Tóm tắt chéo 18 bài báo

### A. Nhóm Detection (`docs/papers/Detection/`, `01`–`11`)

| # | Bài báo | Hướng giải quyết | Thước đo dùng | Kỹ thuật chính |
| :-: | :--- | :--- | :--- | :--- |
| `01` | **Zou et al. (2023)** — *20 Years Survey* | Tổng quan Object Detection | `IoU`, `AP@50`, `mAP`, `FPS` | `FPN`, `Focal Loss`, `NMS`, two-stage vs one-stage / anchor-free |
| `02` | **DETR (2020)** — *Carion et al.* | Dự đoán tập hợp end-to-end | `AP`, `AP50`, `AP75`, `AP_S/M/L`, `Cardinality Error` | $N$ object queries, ghép **Hungarian**, `GIoU + L1 loss` |
| `03` | **YOLOX (2021)** — *Ge et al.* | YOLO anchor-free | `AP`, `AP50`, `FPS`, `Params`, `GFLOPs` | Decoupled Head, **SimOTA**, `Mosaic`, `MixUp` |
| `04` | **SAHI (2022)** — *Akyon et al.* | Vật thể nhỏ trên ảnh lớn | `AP`, `AP50`, `AP_S/M/L`, lỗi **TIDE** (`Loc`, `Sim`, `Oth`, `BG`, `FN`) | Cắt lát `slice_h/w`, `overlap_ratio`, gộp NMS ($T_m, T_d$), Slicing Fine-tuning |
| `05` | **YOLOV (2023)** — *Shi et al.* | Video Object Detection nhanh | `AP50`, `mAP`, `FPS` | Lấy mẫu đa khung ($f_g, f_l$), `FSM` (NMS `0.75`), `FAM` (`MSA`) |
| `06` | **UAV-DETR (2025)** — *Zhang et al.* | Detector riêng cho ảnh UAV | `AP`, `AP50`, `AP_S/M/L`, `Params`, `GFLOPs`, `FPS` | `MSFF-FE` (FFT/IFFT), `FD`, `SAC`, **Inner-SIoU Loss** |
| `07` | **Wang & Zhang (2026)** — *Dual-Interval UAV VOD* | Bù ego-motion drone + VOD nhẹ | `AP50`, `Params`, `FPS_det`, `FPS_e2e`, `Latency` | **GMC** (Homography $H_{t,t-1}, H_{t,t-5}$), ngưỡng $\tau_s, \tau_l$, `DIMI` |
| `08` | **VisDrone (TPAMI 2021)** — *Zhu et al.* | Benchmark DET/VID/SOT/MOT | `AP`, `AP50`, `AP75`, `AR@1/10/100/500`, `MOTA`, `MOTP`, `IDF1`, `IDS`, `FM`, `MT/ML`, `FAF` | 10 lớp đánh giá, `ignored_regions` (cat `0`, `11`, `score=0`), `truncation`, `occlusion` |
| `09` | **UAVDT (ECCV 2018)** — *Du et al.* | Benchmark UAV giao thông | `AP`, `MOTA`, `MOTP`, `IDF1`, `IDP`, `IDR`, `IDS`, `FM`, `MT`, `ML` | 14 thuộc tính bay (độ cao, góc máy, ngày/đêm/sương mù, che khuất) |
| `10` | **SeaDronesSee (2022)** — *Varga et al.* | UAV tìm kiếm cứu nạn biển (4K+) | `AP`, `AP50`, `AP75`, `AR1`, `AR10`, `MOTA`, `IDF1` | Ảnh `3840×2160`–`5456×3632`, metadata độ cao/góc gimbal |
| `11` | **AU-AIR (2020)** — *Bozcan & Kayacan* | UAV giao thông đa cảm biến | `mAP@50`, `FPS`, kích thước mô hình | Đồng bộ frame với GPS, altitude, IMU, vận tốc |

### B. Nhóm Tracking & Giữ ID (`docs/papers/Tracking/`, `12`–`18`)

| # | Bài báo | Hướng giải quyết | Thước đo dùng | Kỹ thuật chính |
| :-: | :--- | :--- | :--- | :--- |
| `12` | **Pei et al. (2019)** — *Kalman Filtering* | Cơ sở toán học Kalman Filter | Sai số trạng thái / hiệp phương sai | $x$, $P$, $F$, $H$, $Q$, $R$, Kalman Gain $K$ |
| `13` | **SORT (2016)** — *Bewley et al.* | Tracking-by-Detection thời gian thực | `MOTA`, `MOTP`, `IDS`, `FM`, `MT`, `ML`, `FPS` | KF 7D $[u,v,s,r,\dot{u},\dot{v},\dot{s}]$, Hungarian theo IoU, `min_hits`, `max_age` |
| `14` | **DeepSORT (2017)** — *Wojke et al.* | Giảm nhảy ID sau che khuất dài | `MOTA`, `MOTP`, `IDS`, `FM`, `MT`, `ML`, `FPS` | KF 8D, Mahalanobis ($t^{(1)}=9.4877$), Re-ID Cosine, Matching Cascade |
| `15` | **ByteTrack (2022)** — *Zhang et al.* | Giữ ID khi mờ/che khuất 1 phần | `HOTA`, `IDF1`, `MOTA`, `IDS`, `FP`, `FN`, `FPS` | Ghép 2 tầng $\mathcal{D}_{\text{high}}$ → $\mathcal{D}_{\text{low}}$, `track_buffer` |
| `16` | **OC-SORT (2023)** — *Cao et al.* | Chống trôi Kalman khi quỹ đạo cong | `HOTA`, `AssA`, `DetA`, `IDF1`, `MOTA`, `IDS`, `FPS` | `ORU` (Re-Update), `OCM` (Momentum), `OCR` (Recovery) |
| `17` | **BoT-SORT (2022)** — *Aharon et al.* | Giữ ID trên camera di chuyển / UAV | `HOTA`, `IDF1`, `MOTA`, `IDS`, `FPS` | KF 8D $[x_c,y_c,w,h,\dot{x}_c,\dot{y}_c,\dot{w},\dot{h}]$, **CMC** (Affine $M_{k-1}^k$), IoU–ReID |
| `18` | **HOTA (IJCV 2021)** — *Luiten et al.* | Thước đo đánh giá MOT hiện đại | `HOTA`, `DetA`, `AssA`, `LocA` | Tách lỗi phát hiện (`DetA`) khỏi lỗi giữ ID (`AssA`) trên $\alpha \in [0.05, 0.95]$ |

---

## 2. Tra nhanh các chỉ số dùng trong dự án

### 2.1 Detection
| Chỉ số | Khóa trong `summary.json` / `eval.yaml` | Hướng tốt | Ý nghĩa ngắn |
| :--- | :--- | :---: | :--- |
| `mAP@50` | `map50` | Cao hơn | Chuẩn đo chính (`conf ≥ 0.001`, `max_det=500`, `IoU=0.50`) |
| `mAP@50:95` | `map_50_95` | Cao hơn | Trung bình AP trên 10 ngưỡng IoU `0.50:0.05:0.95` |
| `Precision / Recall / F1` | `precision`, `recall`, `f1_score` | Cao hơn | Độ chuẩn / độ bắt đủ / trung bình điều hòa tại ngưỡng vận hành |
| `Mean IoU (TP)` | `mean_iou_tp` | Cao hơn | Độ khít trung bình của các khung đoán đúng |
| `Small Recall` | `small_object_recall` | Cao hơn | Tỷ lệ bắt được vật nhỏ diện tích `< 32×32 px` (`1024 px²`) |
| `TP / FP / FN` | `tp`, `fp`, `fn` | TP ↑, FP/FN ↓ | Đúng / báo sai / bỏ sót |
| Phân loại `FP` | `fp_breakdown` (`background`, `localization`, `class_confusion`, `duplicate`) | Thấp hơn | Tách 4 nguyên nhân báo sai |
| Phân loại `FN` | `fn_scale_breakdown` (`small`, `medium`, `large`) | Thấp hơn | Tách bỏ sót theo 3 cỡ vật thể |
| `GT Cardinality` & `MAE` | `gt_object_cardinality_total`, `cardinality_mae_per_frame` | MAE thấp | Tổng vật thể thật và độ lệch đếm TB/ảnh |

### 2.2 Tracking (MOT) & Hiệu năng
| Chỉ số | Khóa trong `eval.yaml` | Hướng tốt | Ý nghĩa ngắn |
| :--- | :--- | :---: | :--- |
| `HOTA` / `DetA` / `AssA` / `LocA` | `hota`, `deta`, `assa`, `loca` | Cao hơn | Đo cân bằng phát hiện (`DetA`), giữ ID (`AssA`) và định vị (`LocA`) |
| `IDF1` (`IDP` / `IDR`) | `idf1`, `idp`, `idr` | Cao hơn | Tỷ lệ giữ cùng 1 ID xuyên suốt video |
| `IDSW` (`IDS`) | `idsw` | Thấp (`→ 0`) | Số lần vật thể bị nhảy đổi ID |
| `MOTA` / `MOTP` | `mota`, `motp` | Cao hơn | Chuẩn CLEAR-MOT cổ điển |
| `Frag` / `MT` / `ML` / `FAF` | `frag`, `mt`, `ml`, `faf` | MT ↑, còn lại ↓ | Độ liền mạch quỹ đạo & báo giả trung bình/frame |
| `FPS_det` / `FPS_trk` / `FPS_e2e` | `fps_det`, `fps_trk`, `fps_e2e` | Cao hơn | Tốc độ detector, tracker và toàn pipeline (`≥ 25–30 FPS` real-time) |

---

## 3. Cấu hình áp dụng trong dự án

| Giai đoạn | File cấu hình / Script | Tham số chính |
| :--- | :--- | :--- |
| Dữ liệu `visdrone_custom` (6 lớp + `ignore`) | [visdrone_custom.yaml](../../configs/visdrone_custom.yaml) · [data/README.md](../../data/README.md) | `nc=6`, chia theo mức video `19` video (`69.9% / 10.0% / 20.1%`), `ignore` cho xe lu/đám đông `<12×12 px` |
| Fine-tune `v3_al508` | [train_visdrone_custom_v3.yaml](../../configs/train_visdrone_custom_v3.yaml) · [train_custom_yolo.py](../../tools/train_custom_yolo.py) | `imgsz=1280`, `AdamW`, `lr0=0.0004`, `wd=0.001`, `cls=1.0`, `erasing=0.0`, `copy_paste=0.20`, `mixup=0.10`, lặp `2×` cho `bicycle/car` |
| Đánh giá Detection | [eval.yaml](../../configs/eval.yaml) · [eval_custom_detector.py](../../tools/eval_custom_detector.py) | `imgsz=1280`, `conf=0.35` (vận hành) / `0.25` (so chuẩn), `map_conf=0.001`, `nms_iou=0.45`, `max_det=500`, `IoU=0.50` |
| Tham chiếu VisDrone-VID | [visdrone_vid.yaml](../../configs/visdrone_vid.yaml) · [prepare_visdrone_vid.py](../../tools/prepare_visdrone_vid.py) | `56/7/17` chuỗi, `train_stride=4`, phủ xám `ignored_regions` trên train |
| Tracking giữ ID | `botsort.yaml` / `bytetrack.yaml` (Ultralytics) | `track_high_thresh=0.25`, `track_low_thresh=0.10`, `track_buffer=30`, `gmc_method=sparseOptFlow`, so sánh `with_reid=False/True` |
