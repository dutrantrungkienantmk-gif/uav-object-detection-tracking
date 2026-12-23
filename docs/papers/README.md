# Tổng quan Tham số & Thước đo từ 18 Bài báo Khoa học (Detection & Tracking)

Tài liệu tổng hợp nhanh **toàn bộ tham số đánh giá (metrics)** và **siêu tham số cấu hình (hyperparameters)** trích từ 18 bài báo khoa học (`Detection/` `01`–`11` và `Tracking/` `12`–`18`) để tiện tra cứu khi huấn luyện, đánh giá và viết báo cáo.

- Mục lục đầy đủ + link arXiv: [references.md](references.md)
- Tóm tắt chi tiết từng bài + công thức toán học: [papers_summary.md](papers_summary.md)
- Quy ước gán nhãn 6 lớp cho `visdrone_custom.mp4`: [labeling_guidelines_custom.md](../report/Detection/labeling_guidelines_custom.md) | [visdrone_custom.yaml](../../configs/visdrone_custom.yaml)
- Quy ước phân hoạch dữ liệu 70/10/20 & chuẩn đánh giá: [experiment_protocol_and_metrics.md](../report/experiment_protocol_and_metrics.md)
- Báo cáo chuyên đề: [Kalman Filter & MOT](../report/Tracking/kalman_filter_and_mot.md) | [Baseline Detection 4K (tham chiếu)](../report/Detection/baseline_yolo11m_4k.md)

---

## 1. Thống kê chéo 18 Bài báo: Tham số & Thước đo từng bài sử dụng

### A. Nhóm Detection (`docs/papers/Detection/`, `01`–`11`)

| # | Bài báo | Bài toán chính | Thước đo đánh giá sử dụng | Tham số / Kỹ thuật cốt lõi |
| :-: | :--- | :--- | :--- | :--- |
| `01` | **Zou et al. (2023)** — *20 Years Survey* | Tổng quan Object Detection | `IoU`, `AP@50`, `mAP`, `FPS` | `FPN`, `Focal Loss`, `NMS`, two-stage vs one-stage / anchor-free |
| `02` | **DETR (2020)** — *Carion et al.* | End-to-end Set Prediction | `AP`, `AP50`, `AP75`, `AP_S/M/L`, **`Cardinality Error`** | $N$ object queries, ghép cặp **Hungarian**, `GIoU + L1 loss`, $\lambda_{\text{iou}}, \lambda_{L1}$ |
| `03` | **YOLOX (2021)** — *Ge et al.* | Anchor-free One-stage YOLO | `AP`, `AP50`, `FPS`, `Params (M)`, `GFLOPs` | Decoupled Head, **SimOTA** ($c_{ij} = L^{\text{cls}} + \lambda L^{\text{reg}}$), `Mosaic`, `MixUp` |
| `04` | **SAHI (2022)** — *Akyon et al.* | Vật thể siêu nhỏ trên ảnh lớn | `AP`, `AP50`, `AP_S/M/L`, lỗi **TIDE** (`Loc`, `Sim`, `Oth`, `BG`, `FN`) | Cắt lát `slice_h/w`, `overlap_ratio`, hợp nhất NMS ($T_m, T_d$), Slicing Fine-tuning (`SF`) |
| `05` | **YOLOV (2023)** — *Shi et al.* | Video Object Detection tốc độ cao | `AP50`, `mAP`, `FPS` | Lấy mẫu đa khung ($f_g, f_l$), `FSM` (top-$a$ proposal, NMS `0.75`), `FAM` (`MSA`) |
| `06` | **UAV-DETR (2025)** — *Zhang et al.* | Detector chuyên biệt ảnh UAV | `AP`, `AP50`, `AP_S/M/L`, `Params`, `GFLOPs`, `FPS` | `MSFF-FE` (FFT/IFFT), `FD`, `SAC` ($\Delta_1, \Delta_2$), **Inner-SIoU Loss** |
| `07` | **Wang & Zhang (2026)** — *Dual-Interval UAV VOD* | Bù ego-motion drone + VOD nhẹ | `AP50`, `Params`, **`FPS_det`**, **`FPS_e2e`**, `Latency (ms)` | **GMC** (Homography $H_{t,t-1}, H_{t,t-5}$), ngưỡng $\tau_s, \tau_l$, `DIMI` soft attention |
| `08` | **VisDrone (TPAMI 2021)** — *Zhu et al.* | Benchmark DET / VID / SOT / MOT | `AP@[.5:.95]`, `AP50`, `AP75`, **`AR@1/10/100/500`**, `MOTA`, `MOTP`, `IDF1`, `IDS`, `FM`, `MT/ML`, `FAF` | 10 lớp đánh giá, vùng `ignored_regions` (cat `0`, `11`, `score=0`), `truncation`, `occlusion` |
| `09` | **UAVDT (ECCV 2018)** — *Du et al.* | Benchmark UAV giao thông | `AP`, `MOTA`, `MOTP`, `IDF1`, `IDP`, `IDR`, `IDS`, `FM`, `MT`, `ML` | 14 thuộc tính bay (độ cao, góc máy, ngày/đêm/sương mù, che khuất) |
| `10` | **SeaDronesSee (2022)** — *Varga et al.* | UAV tìm kiếm cứu nạn biển (4K+) | `AP`, `AP50`, `AP75`, `AR1`, `AR10`, `MOTA`, `IDF1` | Độ phân giải `3840×2160`–`5456×3632`, metadata độ cao/góc gimbal |
| `11` | **AU-AIR (2020)** — *Bozcan & Kayacan* | UAV giao thông đa phương thức | `mAP@50`, `FPS`, kích thước mô hình | Đồng bộ frame video với cảm biến GPS, altitude, IMU, velocity |

### B. Nhóm Tracking & Giữ ID (`docs/papers/Tracking/`, `12`–`18`)

| # | Bài báo | Bài toán chính | Thước đo đánh giá sử dụng | Tham số / Kỹ thuật cốt lõi |
| :-: | :--- | :--- | :--- | :--- |
| `12` | **Pei et al. (2019)** — *Kalman Filtering* | Nền tảng toán học bộ lọc Kalman | Sai số ước lượng trạng thái / hiệp phương sai | Trạng thái $x$, hiệp phương sai $P$, ma trận $F, H$, nhiễu $Q, R$, Kalman Gain $K$ |
| `13` | **SORT (2016)** — *Bewley et al.* | Tracking-by-Detection thời gian thực | `MOTA`, `MOTP`, `IDS`, `FM`, `MT`, `ML`, `FPS` | KF 7D $[u,v,s,r,\dot{u},\dot{v},\dot{s}]$, Hungarian theo `IoU_min`, `min_hits`, `max_age` |
| `14` | **DeepSORT (2017)** — *Wojke et al.* | Giảm nhảy ID sau che khuất dài | `MOTA`, `MOTP`, **`IDS`**, `FM`, `MT`, `ML`, `FPS` | KF 8D, **Mahalanobis** ($t^{(1)}=9.4877$), **Re-ID Cosine** ($d^{(2)}$), $\lambda$, Matching Cascade |
| `15` | **ByteTrack (2022)** — *Zhang et al.* | Giữ ID khi mờ/che khuất 1 phần | **`HOTA`**, **`IDF1`**, `MOTA`, `IDS`, `FP`, `FN`, `FPS` | Ghép 2 tầng $\mathcal{D}_{\text{high}}$ ($\tau_{\text{high}}$) → $\mathcal{D}_{\text{low}}$ ($\tau_{\text{low}}$), `track_buffer` |
| `16` | **OC-SORT (2023)** — *Cao et al.* | Chống trôi Kalman khi quỹ đạo phi tuyến | **`HOTA`**, **`AssA`**, `DetA`, `IDF1`, `MOTA`, `IDS`, `FPS` | **ORU** (Re-Update), **OCM** (Momentum $\lambda$), **OCR** (Recovery) |
| `17` | **BoT-SORT (2022)** — *Aharon et al.* | Giữ ID trên camera di chuyển / UAV | **`HOTA`**, **`IDF1`**, `MOTA`, `IDS`, `FPS` | KF 8D $[x_c,y_c,w,h,\dot{x}_c,\dot{y}_c,\dot{w},\dot{h}]$, **CMC** (Affine $M_{k-1}^k$), `proximity_thresh`, `appearance_thresh` |
| `18` | **HOTA (IJCV 2021)** — *Luiten et al.* | Chuẩn thước đo đánh giá MOT | **`HOTA`**, **`DetA`** (`DetRe`, `DetPr`), **`AssA`** (`AssRe`, `AssPr`), **`LocA`** | Phân rã rõ lỗi phát hiện vs lỗi giữ ID qua dải ngưỡng $\alpha \in [0.05, 0.95]$ |

---

## 2. Bộ Tham số Đánh giá Chuẩn dùng trong Dự án (Tra nhanh để ghi vào bảng kết quả)

### 2.1. Nhóm Detection (Phát hiện đối tượng)
| Tham số | Khóa trong `summary.json` / `eval.yaml` | Hướng tốt | Ý nghĩa ngắn gọn |
| :--- | :--- | :---: | :--- |
| **mAP@50** | `map50` | Càng cao càng tốt | Chuẩn chính trên VisDrone (`conf ≥ 0.001`, `max_det=500`, `IoU=0.50`) |
| **mAP@50:95** | `map_50_95` | Càng cao càng tốt | Trung bình AP qua 10 ngưỡng IoU `0.50:0.05:0.95` (chuẩn COCO/VisDrone) |
| **Precision / Recall / F1** | `precision`, `recall`, `f1_score` | Càng cao càng tốt | Hiệu quả tại điểm làm việc thực tế (`conf ≥ 0.25`) |
| **Mean IoU (TP)** | `mean_iou_tp` | Càng cao càng tốt | Độ khít trung bình của box dự đoán đúng |
| **Small-Object Recall** | `small_object_recall` | Càng cao càng tốt | Tỷ lệ bắt trúng vật thể nhỏ diện tích `< 32×32 px` (`1024 px²`) |
| **TP / FP / FN** | `tp`, `fp`, `fn` | TP ↑, FP/FN ↓ | Số ca đúng / báo nhầm / bỏ sót |
| **Phân rã FP (4 loại)** | `fp_breakdown` (`background`, `localization`, `class_confusion`, `duplicate`) | Càng thấp càng tốt | Xác định nguyên nhân FP để chỉnh loss, ngưỡng NMS hoặc dữ liệu |
| **Phân rã FN (3 cỡ)** | `fn_scale_breakdown` (`small`, `medium`, `large`) | Càng thấp càng tốt | Xác định mô hình bỏ sót chủ yếu ở vật thể nhỏ, vừa hay lớn |
| **GT Cardinality & MAE** | `gt_object_cardinality_total`, `cardinality_mae_per_frame` | MAE càng thấp càng tốt | Tổng số đối tượng thật và sai số đếm trung bình mỗi khung hình |
| **AR@500** | `ar_500` | Càng cao càng tốt | Độ phủ trung bình với giới hạn tối đa `500` box/khung hình |

### 2.2. Nhóm Tracking & Giữ nhất quán ID (MOT)
| Tham số | Khóa trong `eval.yaml` | Hướng tốt | Ý nghĩa ngắn gọn |
| :--- | :--- | :---: | :--- |
| **HOTA** | `hota` | Càng cao càng tốt | Thước đo MOT chuẩn hiện đại: $\sqrt{\text{DetA} \cdot \text{AssA}}$ |
| **DetA / AssA / LocA** | `deta`, `assa`, `loca` | Càng cao càng tốt | Tách rõ chất lượng **phát hiện** (`DetA`), **giữ ID** (`AssA`) và **định vị** (`LocA`) |
| **IDF1 (IDP / IDR)** | `idf1`, `idp`, `idr` | Càng cao càng tốt | Tỷ lệ duy trì cùng 1 ID duy nhất (`#1 → #1`) xuyên suốt video |
| **IDSW (IDS)** | `idsw` | **Càng thấp càng tốt (`→ 0`)** | Số lần một vật thể bị nhảy đổi ID (`#1 → #3/#4`) |
| **MOTA / MOTP** | `mota`, `motp` | Càng cao càng tốt | Chuẩn CLEAR-MOT cổ điển của VisDrone-MOT và UAVDT |
| **Frag (FM)** | `frag` | Càng thấp càng tốt | Số lần quỹ đạo bị đứt đoạn tạm thời rồi bám lại |
| **MT / PT / ML / FAF** | `mt`, `pt`, `ml`, `faf` | MT ↑, ML/FAF ↓ | Tỷ lệ quỹ đạo bám $\ge 80\%$ / $20\text{–}80\%$ / $< 20\%$ và số FP trung bình/frame |

### 2.3. Nhóm Hiệu năng (Efficiency)
| Tham số | Khóa trong `summary.json` / `eval.yaml` | Hướng tốt | Ý nghĩa |
| :--- | :--- | :---: | :--- |
| **FPS_det / avg_det_ms** | `fps_det`, `avg_det_ms` | FPS ↑, ms ↓ | Tốc độ riêng của bước suy luận detector |
| **FPS_trk** | `fps_trk` | FPS ↑ | Tốc độ riêng của bước tracker (Kalman + CMC + Hungarian/Re-ID) |
| **FPS_e2e / avg_e2e_ms** | `fps_e2e`, `avg_e2e_ms` | FPS ↑, ms ↓ | Tốc độ toàn pipeline (mục tiêu real-time `≥ 25–30 FPS`) |
| **Params / GFLOPs** | `params_m`, `gflops` | Càng gọn càng tốt | Chi phí bộ nhớ & tính toán của kiến trúc mạng |

---

## 3. Bảng Tham số Cấu hình Chuẩn để Dùng ngay (Copy/Paste khi chạy code)

| Giai đoạn | File cấu hình | Tham số khuyến nghị chuẩn |
| :--- | :--- | :--- |
| **Dữ liệu dự án (6 lớp + `other`, 70/10/20)** | [visdrone_custom.yaml](../../configs/visdrone_custom.yaml) + [labeling_guidelines_custom.md](../report/Detection/labeling_guidelines_custom.md) | `nc=6` (`person, boat, motorbike, bicycle, truck, car`), `other/ignore` cho xe lu/xe chuyên dụng hiếm & vật `<12×12 px`, chia 3 đoạn liền mạch có đệm `3s` |
| **Chuẩn bị dữ liệu chuẩn VisDrone-VID (tham chiếu)** | [visdrone_vid.yaml](../../configs/visdrone_vid.yaml) + [prepare_visdrone_vid.py](../../tools/prepare_visdrone_vid.py) | `split_mode=official` (`56/7/17` ≈ `70%/8.8%/21.2%`), `train_stride=4`, `val_stride=1`, `test_stride=1`, `mask_ignored_train=True`, `repeat_threshold=0.05`, `max_repeat=3` |
| **Huấn luyện YOLO11m-VID** | [train_yolo11m_vid.yaml](../../configs/train_yolo11m_vid.yaml) | `imgsz=1280`, `epochs=40`, `patience=10`, `optimizer=AdamW`, `lr0=0.0003`, `cos_lr=True`, `box=7.5`, `cls=0.75`, `dfl=1.5`, `mosaic=1.0`, `close_mosaic=10`, `copy_paste=0.15`, `flipud=0.0`, `erasing=0.0` |
| **Đánh giá Detection** | [eval.yaml](../../configs/eval.yaml) + [run_baseline_diagnostic.py](../../tools/run_baseline_diagnostic.py) | `imgsz=1280`, `conf=0.25` (P/R/F1/video), `map_conf=0.001` (mAP), `nms_iou=0.45`, `max_det=500`, `eval_iou=0.50`, `small_object_max_area=1024` |
| **Cắt lát video 4K (SAHI)** | Tham chiếu bài `04_Akyon2022` | `slice_height=1280`, `slice_width=1280`, `overlap_ratio=0.20`, `postprocess_match_threshold=0.50` |
| **Tracking giữ ID (BoT-SORT / ByteTrack)** | Tham chiếu bài `15_ByteTrack`, `17_BoT-SORT` | `track_high_thresh=0.25`, `track_low_thresh=0.10`, `new_track_thresh=0.25`, `track_buffer=30`, `match_thresh=0.80`, `gmc_method=sparseOptFlow`, `with_reid=False` (thử nghiệm thêm `True` để so sánh) |
