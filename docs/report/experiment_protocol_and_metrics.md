# Quy ước Thực nghiệm, Phân hoạch Dữ liệu & Hệ thống Tham số Đánh giá Mô hình

Tài liệu chuẩn hóa quy tắc chia dữ liệu, quy trình huấn luyện và hệ thống chỉ số đánh giá cho bài toán **Phát hiện & Truy vết đa đối tượng trên video UAV/Drone (UAV Video Object Detection & Multi-Object Tracking)**, đối chiếu trực tiếp với 18 bài báo khoa học trong `docs/papers/Detection/` (`01`–`11`) và `docs/papers/Tracking/` (`12`–`18`).

- Báo cáo thực nghiệm Detection: `docs/report/Detection/baseline_yolo11m_4k.md`
- Báo cáo chuyên đề Kalman Filter & Tracking: `docs/report/Tracking/kalman_filter_and_mot.md`

---

## 1. Quy tắc Phân hoạch Dữ liệu Train / Validation / Test (Tỷ lệ ~70 / 10 / 20)

### 1.1. Nguyên tắc bắt buộc cho dữ liệu Video
- **Chia theo chuỗi video (Sequence-level Split), tuyệt đối không chia ngẫu nhiên theo khung hình (frame).** Các frame liền kề trong cùng một video có nền, góc máy và đối tượng gần như trùng lặp; chia theo frame gây rò rỉ dữ liệu thời gian (*temporal data leakage*) làm sai lệch hoàn toàn độ chính xác trên tập Val/Test.
- Mọi tập con sinh ra đều phải qua kiểm tra tự động `verify_no_sequence_leakage` đảm bảo giao giữa 3 tập tên chuỗi `Train ∩ Val = Train ∩ Test = Val ∩ Test = ∅`.

### 1.2. Phân hoạch chuẩn trên `VisDrone2019-VID` (80 chuỗi có nhãn GT công khai)
Ưu tiên giữ nguyên phân hoạch chính thức của benchmark **VisDrone2019-VID** (Zhu et al., IEEE TPAMI) để đảm bảo so sánh công bằng với các bài báo gốc:

| Tập | Nguồn chính thức | Số chuỗi | Số frame gốc | Tỷ lệ theo chuỗi | Tỷ lệ lấy mẫu (`stride`) | Xử lý `ignored_regions` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Train** | `VisDrone2019-VID-train` | `56` | `~24,201` | **70.0%** | `stride = 4` (giữ ~1/4 frame để giảm dư thừa video) | **Mask xám trung tính `(114,114,114)`** trên ảnh train |
| **Validation** | `VisDrone2019-VID-val` | `7` | `~2,846` | **8.8%** (~10%) | `stride = 1` (giữ **100%** frame) | **Giữ nguyên ảnh gốc**, bỏ qua box rơi vào vùng `ignored` lúc tính điểm |
| **Test** | `VisDrone2019-VID-test-dev` | `17` | `~6,635` | **21.2%** (~20%) | `stride = 1` (giữ **100%** frame) | **Giữ nguyên ảnh gốc**, chỉ dùng đánh giá cuối cùng sau khi chốt mô hình |

> **Trường hợp tự gom tập con hoặc mở rộng thêm UAVDT / video tự quay:** Sử dụng chế độ `--split-mode ratio --ratios 0.70 0.10 0.20 --seed 42` trong `tools/prepare_visdrone_vid.py` để chia đúng tỷ lệ **70% / 10% / 20%** theo chuỗi (phân tầng theo độ phân giải, mật độ đối tượng, ngày/đêm và lớp hiếm).

### 1.3. Quy tắc cân bằng trọng số dữ liệu & hàm mất mát
Do phân bố lớp trên VisDrone rất mất cân bằng (`car` và `pedestrian` chiếm >60% tổng số box; `bus`, `truck`, `tricycle`, `awning-tricycle`, `bicycle` rất ít):
1. **Repeat-Factor Sampling không nhân bản ảnh trên đĩa (`train_balanced.txt`):**
   - Với mỗi lớp $c$ có tần suất xuất hiện theo frame $f_c = N_c / N$, hệ số lặp lớp được tính:
     $$r_c = \max\!\left(1,\; \sqrt{\frac{t}{f_c}}\right), \qquad R_i = \min\!\left(R_{\max},\; \left\lceil \max_{c \in \text{frame}_i} r_c \right\rceil\right)$$
   - Mặc định `freq_threshold` $t = 0.05$, `max_repeat` $R_{\max} = 3$. Các đường dẫn được lặp lại trong `data/processed/visdrone_vid/train_balanced.txt` (cấu hình tại `configs/visdrone_vid.yaml`).
2. **Mask `ignored_regions` (category `0`, `11`, `score = 0`) trên tập Train:**
   - Phủ màu xám `(114, 114, 114)` lên vùng bỏ qua chỉ ở tập Train để mô hình không bị phạt FP giả trên xe/người thật nằm trong vùng không gán nhãn.
3. **Trọng số thành phần loss (YOLO11 fine-tuning trong `configs/train_yolo11m_vid.yaml`):**
   - `box = 7.5`, tăng `cls = 0.75` (từ mặc định `0.5`) để giảm nhầm lẫn giữa các lớp gần nhau (`car↔van↔truck↔bus`, `pedestrian↔people`), `dfl = 1.5`.
   - Giữ augmentation bảo toàn vật thể nhỏ (`imgsz = 1280`, `mosaic = 1.0` với `close_mosaic = 10`, `copy_paste = 0.15`, `flipud = 0.0`, `erasing = 0.0`).

### 1.4. Các tệp cấu hình & công cụ thực thi tương ứng
- Chuẩn bị dữ liệu & xuất bảng phân bố lớp: `tools/prepare_visdrone_vid.py` (`src/uav_vod/datasets/prepare_yolo.py`)
- Cấu hình dataset YOLO: `configs/visdrone_vid.yaml`
- Cấu hình mô hình pretrained: `configs/models.yaml`
- Cấu hình huấn luyện YOLO11m trên VID: `configs/train_yolo11m_vid.yaml`
- Cấu hình bộ chỉ số đánh giá: `configs/eval.yaml`

---

## 2. Hệ thống Tham số Đánh giá Mô hình (Tổng hợp từ 18 bài báo khoa học)

Để đánh giá toàn diện hệ thống **Phát hiện + Truy vết đa đối tượng trên video UAV**, báo cáo thực nghiệm cần trình bày đầy đủ **3 nhóm tham số** sau:

### Nhóm A — Tham số Phát hiện Đối tượng (Object Detection)
*Nguồn tham chiếu: Zou et al. (2023), Carion et al. (DETR, 2020), Akyon et al. (SAHI, 2022), Zhu et al. (VisDrone TPAMI, 2021), Du et al. (UAVDT, 2018), Zhang et al. (UAV-DETR, 2025).*

| Nhóm con | Tham số | Công thức / Định nghĩa | Ý nghĩa & Vai trò trong đánh giá UAV |
| :--- | :--- | :--- | :--- |
| **Hình học** | `IoU` / `Mean IoU (TP)` | $\text{IoU} = \frac{|B_p \cap B_{gt}|}{|B_p \cup B_{gt}|}$ | Đo độ khít hình học của bounding box dự đoán đúng |
| **Bộ đếm cơ bản** | `TP`, `FP`, `FN`, `Ignored` | Khớp 1–1 theo `IoU ≥ 0.50` tại điểm làm việc (`conf ≥ 0.25`) | Định lượng trực tiếp số ca đoán đúng, báo nhầm, bỏ sót |
| **Phân rã lỗi FP (TIDE/SAHI)** | `FP_BG`, `FP_LOC`, `FP_CLS`, `FP_DUP` | Báo nhầm nền (`IoU < 0.1`), lệch vị trí (`0.1 ≤ IoU < 0.5`), nhầm lớp, trùng box | Chỉ rõ nguyên nhân gốc của lỗi để điều chỉnh loss/NMS/tracker |
| **Phân rã lỗi FN theo cỡ** | `FN_S`, `FN_M`, `FN_L` | Diện tích GT: Nhỏ (`< 32² px`), Trung bình (`32²–96² px`), Lớn (`≥ 96² px`) | Đặc biệt quan trọng với ảnh UAV độ phân giải cao (2K/4K) |
| **Điểm làm việc** | `Precision (P)`, `Recall (R)`, `F1 (FS)` | $P = \frac{\text{TP}}{\text{TP}+\text{FP}}$, $R = \frac{\text{TP}}{\text{TP}+\text{FN}}$, $F1 = \frac{2PR}{P+R}$ | Đánh giá cân bằng giữa tỷ lệ báo nhầm và bỏ sót tại ngưỡng thực tế |
| **Xếp hạng đa ngưỡng (COCO/VisDrone)** | `AP@50`, `AP@75`, `mAP@50`, `mAP@50:95` | Diện tích dưới đường cong P–R tại `conf ≥ 0.001`, `max_det = 500`; trung bình 10 ngưỡng IoU `0.50:0.05:0.95` | Thước đo chuẩn bắt buộc khi so sánh với các bài báo khoa học |
| **Theo kích thước & độ phủ** | `AP_S`, `AP_M`, `AP_L`, `Small-Object Recall`, `AR@1/10/100/500` | AP/Recall theo kích cỡ hộp & giới hạn số phát hiện tối đa tới `500`/frame | Chuẩn VisDrone dùng `AR@500` vì cảnh UAV mật độ rất đông |
| **Lực lượng tập đối tượng (DETR)** | `GT Object Cardinality`, `Pred Cardinality`, `Cardinality MAE` | $|G_t| = \text{TP}_t + \text{FN}_t$, $\text{MAE} = \frac{1}{T}\sum_t \big||\hat{G}_t| - |G_t|\big|$ | Đo độ chính xác đếm số lượng đối tượng trên từng khung hình |

---

### Nhóm B — Tham số Truy vết Đa đối tượng & Giữ Nhất quán ID (Multi-Object Tracking)
*Nguồn tham chiếu: Luiten et al. (HOTA, IJCV 2021), Bewley et al. (SORT, 2016), Wojke et al. (DeepSORT, 2017), Zhang et al. (ByteTrack, 2022), Cao et al. (OC-SORT, 2023), Aharon et al. (BoT-SORT, 2022), Zhu et al. (VisDrone-MOT, 2021), Du et al. (UAVDT-MOT, 2018).*

Đây là nhóm tham số đo trực tiếp yêu cầu **giữ đúng định danh đối tượng qua các khung hình** (ví dụ đối tượng ở frame 1 mang ID `#1` thì sang frame 2, 3, ..., $T$ vẫn giữ nguyên ID `#1`, không bị nhảy sang `#3`, `#4` hay `N`):

| Nhóm con | Tham số | Công thức / Định nghĩa | Ý nghĩa thực tế |
| :--- | :--- | :--- | :--- |
| **Chuẩn hiện đại (HOTA — IJCV 2021)** | **`HOTA`** | $\text{HOTA}_\alpha = \sqrt{\text{DetA}_\alpha \cdot \text{AssA}_\alpha}$, lấy trung bình theo $\alpha \in [0.05, 0.95]$ | Thước đo cân bằng nhất hiện nay, phân tách rõ chất lượng **phát hiện** và **giữ ID** |
| | **`DetA`** (`DetRe`, `DetPr`) | $\text{DetA} = \frac{|\text{TP}|}{|\text{TP}| + |\text{FN}| + |\text{FP}|}$ | Độ chính xác phát hiện trong chuỗi video |
| | **`AssA`** (`AssRe`, `AssPr`) | $\text{AssA} = \frac{1}{|\text{TP}|} \sum_{c \in \text{TP}} \frac{|\text{TPA}(c)|}{|\text{TPA}(c)| + |\text{FNA}(c)| + |\text{FPA}(c)|}$ | Độ chính xác liên kết ID: phạt trực tiếp các trường hợp nhảy ID hoặc gộp nhầm 2 đối tượng |
| | **`LocA`** | Trung bình IoU trên toàn bộ cặp khớp TP qua các ngưỡng $\alpha$ | Độ chính xác định vị khung bao trong toàn chuỗi bám vết |
| **Nhất quán định danh ID** | **`IDF1`** (`IDP`, `IDR`) | $\text{IDF1} = \frac{2\cdot\text{IDTP}}{2\cdot\text{IDTP} + \text{IDFP} + \text{IDFN}}$ | Tỷ lệ khung hình mà mỗi vật thể giữ đúng **cùng một ID duy nhất** xuyên suốt cả video |
| | **`IDSW`** *(hay `IDS`)* | Số lần 1 đối tượng GT đang mang ID `#k` bị đổi sang ID `#m` khác | **Chỉ số trực diện nhất cho lỗi nhảy ID (`#1 → #3/#4`)** — càng nhỏ càng tốt |
| **Chuẩn CLEAR-MOT (VisDrone/UAVDT)** | **`MOTA`** | $\text{MOTA} = 1 - \frac{\sum_t (\text{FN}_t + \text{FP}_t + \text{IDSW}_t)}{\sum_t \text{GT}_t}$ | Độ chính xác theo dõi tổng hợp (nhạy với FN/FP nhiều hơn IDSW nên luôn báo cáo cùng `IDF1` và `HOTA`) |
| | **`MOTP`** | Trung bình IoU (hoặc khoảng cách) giữa box tracker và GT trên các cặp khớp | Độ chặt hình học của box bám vết |
| **Độ liên tục quỹ đạo** | **`Frag`** *(hay `FM`)* | Số lần một quỹ đạo GT chuyển từ trạng thái đang bám sang bị mất dấu rồi bám lại | Đo mức độ đứt gãy/nhấp nháy quỹ đạo khi che khuất hoặc mờ chuyển động |
| | **`MT` / `PT` / `ML`** | Tỷ lệ quỹ đạo được bám $\ge 80\%$ / $20\%\text{–}80\%$ / $< 20\%$ thời gian sống | Đánh giá khả năng bám bền vững từ đầu tới cuối hành trình đối tượng |
| | **`FAF`** | $\text{FAF} = \frac{\sum_t \text{FP}_t}{T}$ | Số báo nhầm trung bình trên mỗi khung hình |

---

### Nhóm C — Tham số Hiệu năng Thời gian thực & Chi phí Tính toán
*Nguồn tham chiếu: Ge et al. (YOLOX, 2021), Shi et al. (YOLOV, 2023), Wang & Zhang (2026), Bozcan & Kayacan (AU-AIR, 2020).*

| Tham số | Đơn vị | Ý nghĩa |
| :--- | :---: | :--- |
| **`FPS_det`** / **`avg_det_ms`** | `FPS` / `ms` | Tốc độ và độ trễ riêng của mạng detector |
| **`FPS_trk`** / **`avg_trk_ms`** | `FPS` / `ms` | Độ trễ riêng của bộ bám vết (Kalman Filter + CMC + Hungarian/Re-ID) |
| **`FPS_e2e`** / **`avg_e2e_ms`** | `FPS` / `ms` | Tốc độ toàn ống xử lý (đọc frame → detect → track → hậu xử lý), quyết định khả năng chạy real-time (`≥ 25–30 FPS`) |
| **`Params`** / **`GFLOPs`** / **`Model Size`** | `M` / `G` / `MB` | Độ phức tạp mô hình để đánh giá khả năng triển khai trên thiết bị biên UAV |

---

## 3. Cơ chế Kalman Filter & So sánh các Giải pháp Giữ ID (`#1 → #1`) trên Video Camera / UAV

Để một đối tượng ở frame $t$ mang ID `#1` tiếp tục giữ nguyên ID `#1` ở frame $t+1$ thay vì nhảy sang `#3`, `#4` hay `N`, kiến trúc **Tracking-by-Detection** gồm 4 bước cốt lõi:
1. **Dự đoán vị trí bằng Kalman Filter (Predict):** Từ trạng thái frame $t$ (tâm, kích thước, vận tốc), ước lượng vị trí dự kiến của quỹ đạo `#1` ở frame $t+1$:
   $$\hat{x}_{t|t-1} = F x_{t-1|t-1}, \qquad P_{t|t-1} = F P_{t-1|t-1} F^\top + Q$$
2. **Bù chuyển động camera (CMC — đặc biệt quan trọng cho UAV):** Nếu drone xoay/nghiêng/bay nhanh, vị trí dự đoán của Kalman bị lệch theo nền → dùng ma trận biến đổi Affine/Homography (sparse optical flow / ECC / ORB) dịch toàn bộ trạng thái quỹ đạo sang hệ tọa độ khung hình $t+1$.
3. **Tính ma trận chi phí & Ghép cặp tối ưu 1–1 (Hungarian Algorithm):** Ghép các quỹ đạo đang hoạt động với các box detector mới dựa trên kết hợp **IoU** + **khoảng cách Mahalanobis** + **độ tương đồng ngoại hình (Re-ID cosine distance)** (có thêm tầng ghép box điểm thấp như ByteTrack để không đứt ID khi vật thể bị che khuất một phần).
4. **Cập nhật Kalman Filter (Update) & Quản lý vòng đời quỹ đạo (`track_buffer`):** Cập nhật trạng thái bằng quan sát ghép trúng ($K_t = P_{t|t-1} H^\top (H P_{t|t-1} H^\top + R)^{-1}$); nếu tạm mất dấu 1 vài frame, giữ quỹ đạo `#1` trong bộ đệm (`max_age` / `track_buffer = 30` frame) thay vì xóa ngay để khi xuất hiện lại vẫn nối đúng ID `#1`.

| Thuật toán (Bài báo trong `docs/papers/Tracking/`) | Mô hình Kalman & Ghép cặp | Ưu điểm nổi bật | Hạn chế trên UAV & Khi nào nên dùng |
| :--- | :--- | :--- | :--- |
| **SORT** (`13_Bewley2016`) | KF 7 chiều `[u,v,s,r,u',v',s']` + Hungarian theo **IoU** | Cực nhanh (>200 FPS tracker), đơn giản, dễ làm baseline | Nhảy ID mạnh khi che khuất hoặc drone rung/xoay camera |
| **DeepSORT** (`14_Wojke2017`) | KF 8 chiều + **Mahalanobis** + **Re-ID Cosine** + Matching Cascade | Giữ ID tốt sau khi bị che khuất lâu nhờ đặc trưng ngoại hình | Chậm hơn do thêm mạng Re-ID; vật thể UAV `<32×32` px rất mờ nên Re-ID giảm tác dụng |
| **ByteTrack** (`15_Zhang2022`) | KF + **Ghép cặp 2 tầng** (box điểm cao trước, box điểm thấp sau) | Rất nhanh, giảm mạnh `IDSW` và `FN` khi vật thể bị mờ/che khuất tạm thời; không cần Re-ID | Thiếu bù chuyển động camera (CMC) khi UAV đảo góc nhanh |
| **OC-SORT** (`16_Cao2023`) | KF cải tiến lấy **quan sát làm trung tâm** (ORU, OCM, OCR) | Chống trôi sai số Kalman khi quỹ đạo cong/phi tuyến hoặc che khuất kéo dài | Tốt cho cảnh chuyển động phức tạp; có thể kết hợp thêm CMC cho UAV |
| **BoT-SORT** (`17_Aharon2022`) | KF 8 chiều `[xc,yc,w,h,vx,vy,vw,vh]` + **CMC (bù chuyển động camera)** + **ByteTrack 2 tầng** + tùy chọn Re-ID | **Phù hợp nhất cho video UAV/Drone** nhờ bù chuyển động camera (CMC) và đã tích hợp sẵn trong Ultralytics YOLO11 | Tốn thêm độ trễ cho bước CMC (cần chọn chế độ CMC nhẹ như sparse optical flow để giữ FPS cao) |

---

## 4. Lộ trình Thực nghiệm Chuẩn cho Đồ án (Ablation Study)
1. **Mốc 0 (Baseline Detector):** `yolo11m_visdrone` pretrained DET (`imgsz=1280`) — đánh giá Nhóm A & C.
2. **Mốc 1 (Fine-tune VisDrone-VID):** Huấn luyện theo đúng phân hoạch 56/7/17 (`stride=4`, mask `ignored_regions`, `train_balanced.txt`, `cls=0.75`) — so sánh cải thiện `mAP@50`, `F1`, `FP_CLS`.
3. **Mốc 2 (Vật thể nhỏ / Video 4K):** So sánh `SAHI` vs cải tiến tầng `P2` trên chuỗi 4K (`uav0000268_05773_v`) — đối chiếu `Small-Object Recall` và đánh đổi `FPS`.
4. **Mốc 3 (Tích hợp Truy vết giữ ID):** Gắn lần lượt **SORT → ByteTrack → OC-SORT → BoT-SORT (có CMC)** lên detector tốt nhất — báo cáo đầy đủ **Nhóm B (`HOTA`, `DetA`, `AssA`, `IDF1`, `MOTA`, `IDSW`, `Frag`)** và **Nhóm C (`FPS_e2e`)**.
