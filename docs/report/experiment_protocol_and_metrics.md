# Quy ước Thực nghiệm, Chia Tập & Bộ Chỉ số Đánh giá

Tài liệu thống nhất cách chia dữ liệu, cách huấn luyện và các chỉ số đo cho bài toán **Phát hiện & Bám vết đa đối tượng trên video UAV**, dựa trên 18 bài báo trong `docs/papers/`.

- Chi tiết Baseline & Fine-tune: [Detection/baseline_and_v1_custom.md](Detection/baseline_and_v1_custom.md)
- Lý thuyết Kalman Filter & Tracking: [Tracking/kalman_filter_and_mot.md](Tracking/kalman_filter_and_mot.md)

---

## 1. Cách chia dữ liệu Train / Validation / Test (~70 / 10 / 20)

### 1.1 Nguyên tắc bắt buộc với video
- **Chia theo video / địa điểm, không chia ngẫu nhiên theo từng frame.** Các frame kế nhau trong cùng một video có nền và đối tượng gần giống hệt nhau; nếu chia theo frame, mô hình dễ học thuộc nền rồi đạt điểm giả tạo trên `val`/`test` (data leakage).
- Không để 2 tập cùng chứa tên chuỗi hoặc cùng địa điểm quay (`Train ∩ Val = Train ∩ Test = Val ∩ Test = ∅`).

### 1.2 Áp dụng cho bộ dữ liệu thực tế `visdrone_custom` (19 video, `593.8s`)
Chi tiết danh sách 19 video xem tại [data/README.md](../../data/README.md). 5 cặp video quay cùng địa điểm (`01+17`, `03+10`, `04+07`, `05+06`, `16+18`) được gom chung trong cùng 1 tập:

| Tập | Số video | Thời lượng | Tỷ lệ | Khung hình đã trích |
| :--- | :---: | :---: | :---: | :--- |
| **`train/`** | `11` | `415.4s` | `69.9%` | `508` ảnh GT sạch (`visdrone_custom.mp4`, `33,354` box + `66` `ignore`) |
| **`val/`** | `4` | `59.2s` | `10.0%` | `81` ảnh độc lập (đã kiểm định trên CVAT `Job #27..#30`, chờ xuất `labels/`) |
| **`test/`** | `4` | `119.2s` | `20.1%` | `151` ảnh độc lập (giữ kín cho bước chấm điểm cuối) |

### 1.3 Phân hoạch tham chiếu trên `VisDrone2019-VID` (80 chuỗi công khai)
Khi so sánh với benchmark gốc VisDrone (Zhu et al., IEEE TPAMI), giữ đúng 3 tập chính thức (`tools/prepare_visdrone_vid.py`, `configs/visdrone_vid.yaml`):

| Tập | Nguồn VisDrone | Chuỗi | Frame gốc | Tỷ lệ | Stride | Xử lý `ignored_regions` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Train | `VisDrone2019-VID-train` | `56` | `~24,201` | `70.0%` | `4` | Phủ xám `(114,114,114)` trên ảnh train |
| Val | `VisDrone2019-VID-val` | `7` | `~2,846` | `8.8%` | `1` | Giữ nguyên ảnh, bỏ box rơi vào vùng ignore lúc chấm |
| Test | `VisDrone2019-VID-test-dev` | `17` | `~6,635` | `21.2%` | `1` | Giữ nguyên ảnh, chỉ chấm điểm cuối |

### 1.4 Xử lý mất cân bằng lớp khi train
- **Lặp ảnh lớp hiếm (Repeat-Factor Sampling):** không nhân bản file ảnh trên ổ đĩa, chỉ lặp đường dẫn trong danh sách train:
  $$r_c = \max\!\left(1,\; \sqrt{\frac{t}{f_c}}\right), \qquad R_i = \min\!\left(R_{\max},\; \left\lceil \max_{c \in \text{frame}_i} r_c \right\rceil\right)$$
  *(với `visdrone_custom` vòng `v3`, giới hạn `2×` cho `bicycle` và `car` để tránh overfit).*
- **Tăng trọng số loss phân loại & giữ vật nhỏ:** `box = 7.5`, `cls = 0.75–1.0`, `dfl = 1.5`; `imgsz = 1280`, tắt `erasing = 0.0` để không xóa mất vật `< 32×32 px`, dùng thêm `mosaic`, `copy_paste` và `mixup`.

---

## 2. Bộ chỉ số đánh giá (3 nhóm)

### Nhóm A - Phát hiện đối tượng (Detection)

| Chỉ số | Công thức / Định nghĩa | Ý nghĩa |
| :--- | :--- | :--- |
| `IoU` / `Mean IoU (TP)` | $\frac{\lvert B_p \cap B_{gt}\rvert}{\lvert B_p \cup B_{gt}\rvert}$ | Độ chồng khít của các khung đoán đúng |
| `TP`, `FP`, `FN` | Khớp 1–1 tại `IoU ≥ 0.50`, `conf ≥ 0.25` (hoặc `0.35`) | Số vật bắt đúng / báo sai / bỏ sót |
| Phân loại `FP` (4 loại) | `FP_BG` (`IoU < 0.1`), `FP_LOC` (`0.1 ≤ IoU < 0.5`), `FP_CLS` (nhầm lớp), `FP_DUP` (trùng box) | Biết lỗi đến từ nền, lệch khung hay nhầm lớp |
| Phân loại `FN` (3 cỡ) | `FN_S` (`<32² px`), `FN_M` (`32²–96² px`), `FN_L` (`≥96² px`) | Biết mô hình sót chủ yếu ở vật nhỏ, vừa hay lớn |
| `Precision`, `Recall`, `F1` | $P = \frac{\text{TP}}{\text{TP}+\text{FP}}$, $R = \frac{\text{TP}}{\text{TP}+\text{FN}}$, $F1 = \frac{2PR}{P+R}$ | Độ chuẩn, độ bắt đủ và cân bằng giữa 2 số tại ngưỡng chạy thực tế |
| `mAP@50`, `mAP@50:95` | Diện tích dưới đường cong P–R tại `conf ≥ 0.001`, `max_det = 500` | Chỉ số chuẩn để so sánh với bài báo khác |
| `Small Recall`, `AR@500` | Recall riêng nhóm diện tích `< 32×32 px`; độ phủ với tối đa `500` box/ảnh | Đo trực tiếp hiệu quả trên vật thể nhỏ góc UAV |
| `Cardinality MAE` | $\frac{1}{T}\sum_t \big\lvert \lvert \hat{G}_t\rvert - \lvert G_t\rvert \big\rvert$ | Sai số đếm trung bình mỗi khung hình |

### Nhóm B - Bám vết & giữ ID (Multi-Object Tracking)

Đo khả năng giữ nguyên cùng một ID (`#1 → #1`) xuyên suốt video:

| Chỉ số | Công thức / Định nghĩa | Ý nghĩa |
| :--- | :--- | :--- |
| **`HOTA`** | $\text{HOTA}_\alpha = \sqrt{\text{DetA}_\alpha \cdot \text{AssA}_\alpha}$ (trung bình $\alpha \in [0.05, 0.95]$) | Chỉ số MOT chính, cân bằng giữa phát hiện (`DetA`) và giữ ID (`AssA`) |
| `DetA`, `AssA`, `LocA` | Thành phần tách ra từ HOTA | Cho biết lỗi nằm ở detector (`DetA`) hay ở bước nối ID (`AssA`) |
| **`IDF1`** (`IDP`, `IDR`) | $\frac{2\cdot\text{IDTP}}{2\cdot\text{IDTP} + \text{IDFP} + \text{IDFN}}$ | Tỷ lệ frame mà vật thể giữ đúng 1 ID xuyên suốt video |
| **`IDSW`** (`IDS`) | Số lần 1 vật thể thật bị nhảy sang ID khác (`#1 → #3`) | Đo trực tiếp lỗi nhảy ID - càng nhỏ càng tốt |
| `MOTA`, `MOTP` | $\text{MOTA} = 1 - \frac{\sum(\text{FN}+\text{FP}+\text{IDSW})}{\sum \text{GT}}$ | Chuẩn CLEAR-MOT cổ điển của VisDrone/UAVDT |
| `Frag`, `MT/PT/ML`, `FAF` | Số lần đứt track; tỷ lệ bám $\ge 80\%$ / $20\text{–}80\%$ / $< 20\%$; FP TB/frame | Đo độ liền mạch của quỹ đạo |

### Nhóm C - Tốc độ & chi phí tính toán

| Chỉ số | Đơn vị | Ý nghĩa |
| :--- | :---: | :--- |
| `FPS_det` / `avg_det_ms` | `FPS` / `ms` | Tốc độ riêng của bước detect |
| `FPS_trk` / `avg_trk_ms` | `FPS` / `ms` | Tốc độ riêng của bước tracker |
| `FPS_e2e` / `avg_e2e_ms` | `FPS` / `ms` | Tốc độ toàn pipeline (mục tiêu real-time `≥ 25–30 FPS`) |
| `Params` / `GFLOPs` | `M` / `G` | Kích thước và khối lượng tính toán của mạng |

---

## 3. Tóm tắt các thuật toán Tracking giữ ID

Luồng Tracking-by-Detection gồm 4 bước: (1) **Kalman Predict** dự đoán vị trí frame tiếp theo → (2) **CMC** bù chuyển động nền khi drone xoay/bay → (3) **Hungarian** ghép cặp 1–1 giữa track cũ và box mới (IoU / Mahalanobis / Re-ID) → (4) **Kalman Update** & giữ track tạm mất dấu trong `track_buffer` (thường `30` frame) thay vì xóa ngay.

| Thuật toán | Cơ chế chính | Điểm mạnh | Lưu ý trên UAV |
| :--- | :--- | :--- | :--- |
| **SORT** | KF 7D + Hungarian theo IoU | Rất nhanh, gọn | Hay nhảy ID khi che khuất hoặc drone xoay |
| **DeepSORT** | KF 8D + Mahalanobis + Re-ID | Giữ ID tốt sau che khuất dài | Chậm hơn; vật UAV `<32px` mờ nên Re-ID kém hiệu quả |
| **ByteTrack** | KF + ghép 2 tầng (`conf` cao trước, `conf` thấp sau) | Nhanh, giảm sót & giảm `IDSW` khi vật bị mờ/khuất 1 phần | Chưa có bù chuyển động camera (CMC) |
| **OC-SORT** | KF lấy quan sát làm trung tâm (`ORU`, `OCM`, `OCR`) | Ít trôi khi quỹ đạo cong hoặc khuất lâu | Nên đi kèm CMC nếu drone rung mạnh |
| **BoT-SORT** | KF 8D + **CMC** + ByteTrack 2 tầng + tùy chọn Re-ID | **Hợp nhất cho UAV** nhờ CMC, tích hợp sẵn trong Ultralytics | Nên dùng `sparseOptFlow` để giữ tốc độ cao |

---

## 4. Lộ trình thực nghiệm của dự án

1. **Mốc 0 (Baseline):** chấm `yolo11m_visdrone` và `yolo11s_coco` trên 6 lớp (`imgsz=1280`).
2. **Mốc 1 (Fine-tune 3 vòng):** train `v1 → v2_tuned → v3_al508` trên `visdrone_custom` (đã hoàn tất trên tập nội bộ).
3. **Mốc 2 (Kiểm thử độc lập chống rò rỉ):** xuất nhãn `val/` (`81` ảnh) và `test/` (`151` ảnh) từ 8 video mới để chấm lại toàn bộ các mốc.
4. **Mốc 3 (Tracking):** gắn **ByteTrack** và **BoT-SORT (CMC)** vào detector tốt nhất, đo `HOTA`, `IDF1`, `MOTA`, `IDSW`, `FPS_e2e`.
