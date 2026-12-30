# Tóm tắt 18 Bài báo & Ký hiệu Chính

Tóm tắt ngắn gọn ý tưởng, kết quả và công thức chính trích từ 18 file PDF trong `docs/papers/Detection/` (`01`–`11`) và `docs/papers/Tracking/` (`12`–`18`).

---

## Phần I — Tóm tắt từng bài báo

### Nhóm 1: Nền tảng Object Detection

#### 1. Object Detection in 20 Years: A Survey (`01_Zou2023`, 22 trang)
- **Tác giả:** Z. Zou et al. (IEEE Proceedings, 2023).
- **Ý chính:** Chia lịch sử Object Detection thành giai đoạn đặc trưng thủ công (Viola-Jones, HOG, DPM) và học sâu (từ 2014) với 2 nhánh **Two-stage** (R-CNN → Faster R-CNN → FPN) và **One-stage / Anchor-free / Transformer** (YOLO, SSD, RetinaNet, CenterNet, DETR). Tổng hợp các kỹ thuật nền: `FPN`, `Focal Loss`, `NMS` và các thước đo `IoU`, `AP@50`, `mAP`, `FPS`.

#### 2. DETR (`02_Carion2020`, 26 trang)
- **Tác giả:** N. Carion et al. (ECCV, 2020).
- **Ý chính:** Đưa detection về dự đoán tập hợp (set prediction) không cần anchor hay NMS: CNN backbone → Transformer Encoder–Decoder với $N$ object queries → xuất song song $N$ cặp `(lớp hoặc ∅, box)`. Dùng thuật toán **Hungarian** ghép 1–1 tối ưu giữa dự đoán $\hat{y}$ và nhãn thật $y$.
- **Công thức chính:**
  $$\hat{\sigma} = \arg\min_{\sigma \in \mathfrak{S}_N} \sum_{i=1}^N \mathcal{L}_{\text{match}}(y_i, \hat{y}_{\sigma(i)})$$
  $$\mathcal{L}_{\text{Hungarian}}(y, \hat{y}) = \sum_{i=1}^{N} \left[ -\log \hat{p}_{\hat{\sigma}(i)}(c_i) + \mathbb{1}_{\{c_i \neq \emptyset\}} \left(\lambda_{\text{iou}} \mathcal{L}_{\text{iou}}(b_i, \hat{b}_{\hat{\sigma}(i)}) + \lambda_{L1} \|b_i - \hat{b}_{\hat{\sigma}(i)}\|_1\right) \right]$$
  *(theo dõi thêm **cardinality error**: sai số đếm số vật thể khác $\emptyset$).*

#### 3. YOLOX (`03_Ge2021`, 7 trang)
- **Tác giả:** Z. Ge et al. (2021).
- **Ý chính:** Nâng cấp họ YOLO với 4 thay đổi: **Anchor-free**, **Decoupled Head** (tách nhánh phân loại và hồi quy box), augmentation **Mosaic + MixUp**, và gán nhãn động **SimOTA** với chi phí $c_{ij} = L_{ij}^{\text{cls}} + \lambda L_{ij}^{\text{reg}}$. YOLOX-L đạt `50.0%` AP COCO ở `68.9 FPS` (V100); là nền trực tiếp của YOLOV.

#### 4. SAHI (`04_Akyon2022`, 5 trang)
- **Tác giả:** F. C. Akyon et al. (ICIP, 2022).
- **Ý chính:** Cải thiện nhận diện vật nhỏ trên ảnh UAV/vệ tinh mà không sửa kiến trúc mạng: cắt ảnh thành các lát chồng lấp (`PO`, ví dụ `640×640`), chạy suy luận từng lát + ảnh gốc (`FI`) rồi gộp bằng NMS ($T_m, T_d$). Trên VisDrone, chỉ cắt lát khi suy luận (`SAHI`) tăng `+5.1%` đến `+6.8%` AP; kết hợp train trên lát cắt (`SF`) tăng `+12.7%` đến `+14.5%` AP. Phân tích lỗi theo TIDE (`Loc`, `Sim`, `Oth`, `BG`, `FN`).

---

### Nhóm 2: Video Object Detection & Mô hình UAV

#### 5. YOLOV (`05_Shi2023`, 9 trang)
- **Tác giả:** Y. Shi, N. Wang, X. Guo (AAAI, 2023).
- **Ý chính:** Giảm lỗi do mờ chuyển động và che khuất trong video bằng 2 module sau YOLOX: (1) **FSM** chọn top-$a$ ứng viên từ $f$ khung hình lấy mẫu (`f_g` toàn cục / `f_l` cục bộ) kèm NMS `0.75`; (2) **FAM** dùng Multi-Head Self-Attention (`MSA`) kèm cặp điểm `(cls, IoU)` để truyền đặc trưng từ khung rõ sang khung mờ. Đạt `87.5%` AP50 ở `> 30 FPS` trên ImageNet VID (RTX 2080Ti).
- **Công thức:** $\text{SA}(Z) = \text{softmax}(QK^\top / \sqrt{d})V$, $\text{MSA}(Z) = \text{concat}(\text{SA}_1, \dots, \text{SA}_m)$.

#### 6. UAV-DETR (`06_Zhang2025`, 7 trang)
- **Tác giả:** H. Zhang et al. (2025).
- **Ý chính:** Cải tiến RT-DETR cho ảnh UAV bằng: **MSFF-FE** (tích chập đa tỉ lệ + lọc miền tần số FFT/IFFT), **FD** (giảm mẫu giữ chi tiết tần số cao), **SAC** (căn chỉnh đặc trưng bằng offset 2D $\Delta_1, \Delta_2$ qua `GridSample`) và **Inner-SIoU Loss**:
  $$L_{\text{Inner-SIoU}} = L_{\text{SIoU}} + \text{IoU} - \text{Inner-IoU}$$
  Trên VisDrone-2019-DET, UAV-DETR-R18 tăng AP `26.7 → 29.8` và AP50 `44.6 → 48.8` so với RT-DETR-R18.

#### 7. Dual-Interval Motion Cues for UAV VOD (`07_Wang2026`, 8 trang)
- **Tác giả:** L. Wang, F. Zhang (2026).
- **Ý chính:** Tách chuyển động nền của drone (**ego-motion**) khỏi chuyển động vật thể mà không dùng optical flow nặng: (1) **GMC** căn chỉnh khung $I_{t-1}$ ($k=1$) và $I_{t-5}$ ($k=5$) về $I_t$ qua Homography $H_{t,t-k}$, tính sai khác $\Delta_{t,k} = |I_t - \tilde{I}_{t-k}| \odot R_{t-k}$, lọc ngưỡng $\tau_s, \tau_l$ và lấy giao `AND` ra mặt nạ $M$; (2) **DIMI** tiêm $M$ vào `P3/P4/P5` của YOLOv8n dạng $F_{\text{out}} = F(1 + A)$; (3) Train dùng SIFT+RANSAC, suy luận dùng ORB nhẹ. Trên VisDrone-VID (`56` train / `7` val) đạt `25.8` AP50 với `3.01M` tham số, `75.8 FPS_det` / `36.8 FPS_e2e` trên Jetson Orin Nano.

---

### Nhóm 3: Bộ dữ liệu & Benchmark UAV

#### 8. VisDrone (`08_Zhu2021`, 20 trang)
- **Tác giả:** P. Zhu et al. (IEEE TPAMI, 2021).
- **Ý chính:** Benchmark UAV chuẩn gồm `263` video (`179,264` frame) + `10,209` ảnh tĩnh, `>2.5M` box cho `10` lớp (`pedestrian`, `person`, `car`, `van`, `bus`, `truck`, `motor`, `bicycle`, `awning-tricycle`, `tricycle`) trên 4 tác vụ `DET`, `VID`, `SOT`, `MOT`. Chỉ rõ mất cân bằng lớp (`car` gấp `>40×` `awning-tricycle`) và dùng chuẩn `AR@500`, `ignored_regions`.

#### 9. UAVDT (`09_Du2018`, 17 trang)
- **Tác giả:** D. Du et al. (ECCV, 2018).
- **Ý chính:** `100` chuỗi video giao thông UAV (`~80,000` frame, `1080×540`, `30 FPS`, `~0.84M` box) gán kèm `14` thuộc tính bay (thời tiết, độ cao, góc máy, che khuất). Cho thấy detector/tracker mạnh trên ảnh mặt đất (KITTI) giảm mạnh khi lên video drone (AP tụt từ `~70%` xuống `~34%`; SORT giảm MOTA mạnh do camera di chuyển).

#### 10. SeaDronesSee (`10_Varga2022`, 11 trang)
- **Tác giả:** L. A. Varga et al. (WACV, 2022).
- **Ý chính:** Benchmark tìm kiếm cứu nạn trên biển từ UAV ảnh 4K+ (`3840×2160` tới `5456×3632`), `>54,000` frame (MOT `22` clip, SOT `208` clip), bay cao `5–260m`, có metadata độ cao/góc gimbal và các lớp `swimmer`, `floater`, `boat`, `life jacket`.

#### 11. AU-AIR (`11_Bozcan2020`, 7 trang)
- **Tác giả:** I. Bozcan, E. Kayacan (ICRA, 2020).
- **Ý chính:** Tập đa cảm biến (`8` video, `32,823` frame trích ở `5 FPS`, `132,034` box, `8` lớp giao thông) đồng bộ với GPS, độ cao, vận tốc và IMU; đo baseline trên các mạng nhẹ (YOLOv3-Tiny, MobileNetv2-SSDLite).

---

### Nhóm 4: Kalman Filter & Multi-Object Tracking

#### 12. Elementary Introduction to Kalman Filtering (`12_Pei2019`, 14 trang)
- **Tác giả:** Y. Pei et al. (Communications of the ACM, 2019).
- **Ý chính:** Trình bày toán học bộ lọc Kalman tuyến tính với 2 bước đệ quy:
  - **Predict:** $\hat{x}_{k|k-1} = F_k \hat{x}_{k-1|k-1} + B_k u_k$, $\; P_{k|k-1} = F_k P_{k-1|k-1} F_k^\top + Q_k$.
  - **Update:** $K_k = P_{k|k-1} H_k^\top (H_k P_{k|k-1} H_k^\top + R_k)^{-1}$, $\; \hat{x}_{k|k} = \hat{x}_{k|k-1} + K_k (z_k - H_k \hat{x}_{k|k-1})$, $\; P_{k|k} = (I - K_k H_k) P_{k|k-1}$.

#### 13. SORT (`13_Bewley2016`, 5 trang)
- **Tác giả:** A. Bewley et al. (ICIP, 2016).
- **Ý chính:** Khung Tracking-by-Detection tối giản: KF 7 chiều $[u, v, s, r, \dot{u}, \dot{v}, \dot{s}]^\top$ + Hungarian theo IoU (`IoU_min`), quản lý track bằng `min_hits` và `max_age`. Rất nhanh nhưng dễ nhảy ID khi che khuất hoặc camera xoay.

#### 14. DeepSORT (`14_Wojke2017`, 5 trang)
- **Tác giả:** N. Wojke, A. Bewley, D. Paulus (ICIP, 2017).
- **Ý chính:** Nâng cấp SORT bằng KF 8 chiều + ghép kết hợp khoảng cách **Mahalanobis** ($d^{(1)}$, ngưỡng $\chi^2$: $9.4877$) với khoảng cách **Re-ID Cosine** ($d^{(2)}$) theo $c_{i,j} = \lambda d^{(1)} + (1-\lambda) d^{(2)}$ và **Matching Cascade**. Giảm `~45%` `IDSW` so với SORT trên MOT16.

#### 15. ByteTrack (`15_Zhang2022`, 14 trang)
- **Tác giả:** Y. Zhang et al. (ECCV, 2022).
- **Ý chính:** Không bỏ sớm các box có điểm tin cậy thấp (vốn thường là vật bị mờ/khuất 1 phần). Ghép 2 tầng chỉ dùng KF + IoU: Tầng 1 ghép $\mathcal{D}_{\text{high}}$ ($\ge \tau_{\text{high}}$); Tầng 2 lấy track còn lại ghép tiếp với $\mathcal{D}_{\text{low}}$ ($\tau_{\text{low}} \le \text{score} < \tau_{\text{high}}$). Đạt `80.3` MOTA, `77.3` IDF1, `63.1` HOTA trên MOT17 ở `~30 FPS`.

#### 16. OC-SORT (`16_Cao2023`, 21 trang)
- **Tác giả:** J. Cao et al. (CVPR, 2023).
- **Ý chính:** Giảm sai số trôi Kalman khi vật đổi hướng hoặc khuất lâu bằng 3 cơ chế không cần Re-ID: **ORU** (nội suy cập nhật ngược Kalman khi tái xuất hiện), **OCM** (thêm hướng chuyển động thật vào chi phí $C = C_{\text{IoU}} + \lambda C_v$) và **OCR** (ghép cứu hộ bằng quan sát gần nhất).

#### 17. BoT-SORT (`17_Aharon2022`, 13 trang)
- **Tác giả:** N. Aharon et al. (2022).
- **Ý chính:** Phù hợp cho UAV/camera di động nhờ 3 cải tiến: (1) KF 8 chiều ước lượng thẳng $(x_c, y_c, w, h, \dot{x}_c, \dot{y}_c, \dot{w}, \dot{h})$; (2) **CMC** ước lượng Affine $M_{k-1}^k$ để dịch trạng thái Kalman theo nền: $\hat{x}'_{k|k-1} = \tilde{M}_{k-1}^k \hat{x}_{k|k-1} + \tilde{T}_{k-1}^k$, $\; P'_{k|k-1} = \tilde{M}_{k-1}^k P_{k|k-1} (\tilde{M}_{k-1}^k)^\top$; (3) gộp chi phí $C_{i,j} = \min(d_{i,j}^{\text{iou}}, \hat{d}_{i,j}^{\text{cos}})$. Tích hợp sẵn trong Ultralytics (`botsort.yaml`).

#### 18. HOTA (`18_Luiten2021`, 28 trang)
- **Tác giả:** J. Luiten et al. (IJCV, 2021).
- **Ý chính:** Khắc phục việc `MOTA` thiên về phát hiện còn `IDF1` thiên về liên kết bằng thước đo cân bằng **HOTA** trên dải ngưỡng $\alpha \in [0.05, 0.95]$:
  $$\text{HOTA}_\alpha = \sqrt{\text{DetA}_\alpha \cdot \text{AssA}_\alpha}, \qquad \mathcal{A}(c) = \frac{|\text{TPA}(c)|}{|\text{TPA}(c)| + |\text{FNA}(c)| + |\text{FPA}(c)|}$$
  Phân rã thành 5 thành phần độc lập: `DetRe`, `DetPr`, `AssRe`, `AssPr`, `LocA`.

---

## Phần II — Bảng tra cứu ký hiệu nhanh

### 1. Detection
| Ký hiệu | Ý nghĩa ngắn |
| :--- | :--- |
| `GT` | Ground Truth — nhãn đáp án thật |
| `IoU` | Tỉ lệ giao trên hợp $\|B_p \cap B_{gt}\| / \|B_p \cup B_{gt}\|$ |
| `GIoU / SIoU / Inner-IoU` | Các biến thể loss cải tiến từ IoU cho vật nhỏ |
| `TP / FP / FN` | Bắt đúng / báo sai / bỏ sót |
| `AP50 / AP75 / mAP` | Diện tích đường cong P–R tại IoU `0.50`, `0.75` hoặc trung bình `0.50:0.95` |
| `AP_S / AP_M / AP_L` | AP theo cỡ vật thể: nhỏ (`<32² px`), vừa (`32²–96² px`), lớn (`>96² px`) |
| `AR@1/10/100/500` | Recall trung bình với giới hạn số box tối đa mỗi ảnh (`AR@500` chuẩn VisDrone) |
| `GT Cardinality` / `MAE` | Tổng số vật thật và sai số đếm trung bình mỗi khung hình |
| `FPS_det` / `FPS_e2e` | Tốc độ riêng detector vs tốc độ toàn pipeline |

### 2. Multi-Object Tracking
| Ký hiệu | Ý nghĩa ngắn |
| :--- | :--- |
| `HOTA` | Thước đo MOT cân bằng: $\sqrt{\text{DetA} \cdot \text{AssA}}$ |
| `DetA / AssA / LocA` | Độ chính xác phát hiện / liên kết giữ ID / định vị trong HOTA |
| `MOTA / MOTP` | Chuẩn CLEAR-MOT: $1 - \frac{\sum(\text{FN}+\text{FP}+\text{IDS})}{\sum \text{GT}}$ và độ khớp vị trí |
| `IDF1` (`IDP / IDR`) | Tỷ lệ giữ cùng một ID xuyên suốt video |
| `IDS` (`IDSW`) | Số lần một vật thể bị nhảy đổi ID (`#1 → #3`) |
| `FM` (`Frag`) | Số lần quỹ đạo bị đứt đoạn rồi nối lại |
| `MT / PT / ML` | Tỷ lệ quỹ đạo bám được $\ge 80\%$ / $20\text{–}80\%$ / $< 20\%$ thời gian sống |
| `FAF` | Số báo sai (FP) trung bình mỗi frame |

### 3. Thuật ngữ kỹ thuật xuất hiện trong 18 bài
| Ký hiệu | Bài báo | Ý nghĩa |
| :--- | :--- | :--- |
| `NMS` | Zou2023, SAHI, YOLOV | Lọc bỏ box trùng lặp |
| `SimOTA` | YOLOX | Gán nhãn động tối ưu theo chi phí phân loại + hồi quy |
| `SAHI / SF` | SAHI | Cắt lát ảnh suy luận và fine-tune cho vật nhỏ |
| `FSM / FAM / MSA` | YOLOV | Chọn ứng viên & gộp đặc trưng đa khung bằng Self-Attention |
| `MSFF-FE / FD / SAC` | UAV-DETR | Hợp nhất đa tỉ lệ tăng cường tần số (FFT) & căn chỉnh đặc trưng |
| `GMC / DIMI` | Wang2026 | Bù chuyển động nền bằng Homography & tiêm mặt nạ chuyển động vào FPN |
| `KF (x, P, F, H, Q, R, K)` | Pei2019, SORT | Bộ lọc Kalman dự đoán–cập nhật vị trí và vận tốc |
| `BYTE (D_high, D_low)` | ByteTrack | Ghép cặp 2 tầng giữ lại box điểm thấp khi bị mờ/khuất |
| `ORU / OCM / OCR` | OC-SORT | Cập nhật ngược Kalman & cứu quỹ đạo phi tuyến từ quan sát thật |
| `CMC` | BoT-SORT | Bù chuyển động camera cho trạng thái Kalman (rất cần cho UAV) |
