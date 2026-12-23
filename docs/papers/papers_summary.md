# Tổng hợp 18 bài báo khoa học & Hệ thống ký hiệu quan trọng

Tài liệu tóm tắt nội dung cốt lõi, đóng góp, số liệu thực nghiệm và hệ thống ký hiệu toán học/đánh giá trích trực tiếp từ 18 file PDF trong `docs/papers/Detection/` (`01`–`11`) và `docs/papers/Tracking/` (`12`–`18`).

---

## Phần I — Tóm tắt chi tiết từng bài báo

### Nhóm 1: Nền tảng & Tổng quan Object Detection

#### 1. Object Detection in 20 Years: A Survey (`01_Zou2023_...1905.05055.pdf`, 22 trang)
* **Tác giả:** Zhengxia Zou, Keyan Chen, Zhenwei Shi, Yuhong Guo, Jieping Ye (IEEE Proceedings, 2023).
* **Nội dung chính:**
  * Hệ thống hóa hơn 20 năm phát triển Object Detection thành 2 kỷ nguyên: **Truyền thống** (Viola-Jones, HOG, DPM dùng đặc trưng thủ công) và **Học sâu** (từ 2014).
  * Phân loại 2 nhánh học sâu cốt lõi: **Two-stage** (*coarse-to-fine*: R-CNN → SPPNet → Fast R-CNN → Faster R-CNN → FPN) và **One-stage** (YOLO, SSD, RetinaNet), cùng làn sóng **Anchor-free / Keypoint / End-to-end** (CornerNet, CenterNet, DETR).
  * Tổng kết các kỹ thuật lõi: multi-scale feature fusion (FPN), Focal Loss xử lý mất cân bằng lớp, Non-Maximum Suppression (NMS), tăng tốc suy luận, tập dữ liệu (VOC, ILSVRC, MS COCO) và bộ thước đo (IoU, AP, mAP, FPS).
* **Ký hiệu quan trọng:** `mAP`, `AP@.5`, `FPS`, `Two-stage` vs `One-stage`, `FPN`, `NMS`.

#### 2. End-to-End Object Detection with Transformers — DETR (`02_Carion2020_...2005.12872.pdf`, 26 trang)
* **Tác giả:** Nicolas Carion, Francisco Massa, Gabriel Synnaeve, Nicolas Usunier, Alexander Kirillov, Sergey Zagoruyko (Facebook AI, ECCV 2020).
* **Nội dung chính:**
  * Định nghĩa lại Object Detection thành bài toán **dự đoán tập hợp trực tiếp (direct set prediction)**, loại bỏ hoàn toàn **anchor boxes** và **NMS**.
  * Kiến trúc gồm 3 phần: CNN backbone → Transformer Encoder–Decoder với tập cố định $N$ **object queries** học được → FFN xuất song song $N$ dự đoán (lớp hoặc $\emptyset$ — không có vật thể, và tọa độ box).
  * Dùng **thuật toán Hungarian** để ghép cặp 1–1 tối ưu giữa tập dự đoán $\hat{y}$ và tập GT $y$ (được đệm thêm $\emptyset$ cho đủ kích thước $N$).
* **Công thức & ký hiệu quan trọng:**
  * $y = \{(c_i, b_i)\}_{i=1}^N$: tập nhãn thật (GT), với $c_i$ là lớp (có thể là $\emptyset$ — *no object*) và $b_i \in [0, 1]^4$ là tọa độ tâm + kích thước chuẩn hóa.
  * $\hat{y} = \{\hat{y}_i\}_{i=1}^N$: tập $N$ dự đoán đầu ra cố định ($N \gg$ số vật thể thực tế).
  * $\hat{\sigma} = \arg\min_{\sigma \in \mathfrak{S}_N} \sum_{i=1}^N \mathcal{L}_{\text{match}}(y_i, \hat{y}_{\sigma(i)})$: phép hoán vị ghép cặp tối ưu tìm bằng thuật toán Hungarian.
  * Hàm mất mát Hungarian:
    $$\mathcal{L}_{\text{Hungarian}}(y, \hat{y}) = \sum_{i=1}^{N} \left[ -\log \hat{p}_{\hat{\sigma}(i)}(c_i) + \mathbb{1}_{\{c_i \neq \emptyset\}} \mathcal{L}_{\text{box}}(b_i, \hat{b}_{\hat{\sigma}(i)}) \right]$$
  * Hàm mất mát bounding box bất biến tỉ lệ:
    $$\mathcal{L}_{\text{box}}(b_i, \hat{b}_{\sigma(i)}) = \lambda_{\text{iou}} \mathcal{L}_{\text{iou}}(b_i, \hat{b}_{\sigma(i)}) + \lambda_{L1} \|b_i - \hat{b}_{\sigma(i)}\|_1$$
    *(với $\mathcal{L}_{\text{iou}}$ là Generalized IoU — GIoU loss; ngoài ra báo cáo theo dõi thêm **cardinality error** là sai số đếm số vật thể không thuộc $\emptyset$).*

#### 3. YOLOX: Exceeding YOLO Series in 2021 (`03_Ge2021_...2107.08430.pdf`, 7 trang)
* **Tác giả:** Zheng Ge, Songtao Liu, Feng Wang, Zeming Li, Jian Sun (Megvii, 2021).
* **Nội dung chính:**
  * Cải tiến họ YOLO với 4 điểm đột phá: chuyển sang **Anchor-free**, dùng **Decoupled Head** (tách riêng nhánh phân loại và nhánh hồi quy tọa độ + IoU), tăng cường dữ liệu mạnh (**Mosaic + MixUp**), và chiến lược gán nhãn động **SimOTA** (xấp xỉ bài toán vận tải tối ưu bằng dynamic top-$k$).
  * Đạt 50.0% AP trên COCO ở 68.9 FPS (YOLOX-L trên V100); phiên bản siêu nhẹ YOLOX-Nano chỉ 0.91M tham số, 1.08G FLOPs (25.3% AP). Là **backbone nền tảng trực tiếp của YOLOV**.
* **Công thức & ký hiệu quan trọng:**
  * Chi phí ghép cặp trong SimOTA giữa nhãn thật $g_i$ và dự đoán $p_j$:
    $$c_{ij} = L_{ij}^{\text{cls}} + \lambda L_{ij}^{\text{reg}}$$
    với $L_{ij}^{\text{cls}}$ là loss phân loại, $L_{ij}^{\text{reg}}$ là loss hồi quy box, $\lambda$ là hệ số cân bằng.

#### 4. Slicing Aided Hyper Inference and Fine-tuning — SAHI (`04_Akyon2022_...2202.06934.pdf`, 5 trang)
* **Tác giả:** Fatih Cagatay Akyon, Sinan Onur Altinuc, Alptekin Temizel (ICIP 2022).
* **Nội dung chính:**
  * Giải quyết bài toán **vật thể nhỏ trên ảnh độ phân giải cao từ drone/vệ tinh** (VisDrone2019-DET, xView) mà không cần thay đổi kiến trúc detector.
  * Cắt ảnh gốc thành các mảnh (patches) chồng lấp nhau (ví dụ $640 \times 640$ hoặc $400 \times 400$), suy luận trên từng mảnh + toàn ảnh gốc, sau đó hợp nhất kết quả về tọa độ ảnh gốc bằng NMS.
  * Trên VisDrone, chỉ dùng **SAHI** lúc suy luận đã tăng AP thêm **+5.1% đến +6.8%**; kết hợp thêm **SF (Slicing Aided Fine-tuning)** giúp tăng tổng cộng **+12.7% đến +14.5% AP** (với FCOS, VFNet, TOOD).
* **Ký hiệu quan trọng:**
  * `SF` (Slicing aided Fine-tuning), `SAHI` (Slicing Aided Hyper Inference), `FI` (Full Image inference), `PO` (Overlapping Patches).
  * `T_m`: ngưỡng IoU để ghép cặp box khi hợp nhất NMS; `T_d`: ngưỡng xác suất tin cậy tối thiểu để giữ lại dự đoán.
  * Phân tích lỗi chuẩn COCO/TIDE: `C75`, `C50`, `Loc` (lỗi định vị), `Sim` (nhầm siêu lớp), `Oth` (nhầm lớp khác), `BG` (báo nhầm nền — FP), `FN` (bỏ sót).

---

### Nhóm 2: Video Object Detection & Mô hình chuyên biệt cho UAV/Drone

#### 5. YOLOV: Making Still Image Object Detectors Great at Video Object Detection (`05_Shi2023_...2208.09686.pdf`, 9 trang)
* **Tác giả:** Yuheng Shi, Naiyan Wang, Xiaojie Guo (Tianjin Univ. & TuSimple, AAAI 2023).
* **Nội dung chính:**
  * Khắc phục tình trạng suy giảm chất lượng khung hình video (mờ chuyển động, mất nét, che khuất) bằng cách **tổng hợp đặc trưng đa khung hình ở cấp vùng sau bộ phát hiện one-stage** (thay vì two-stage RPN chậm chạp).
  * Quy trình 2 module:
    1. **FSM (Feature Selection Module):** Từ đầu ra YOLOX trên $f$ khung hình lấy mẫu, chọn top-$k$ (hoặc $a$) ứng viên tự tin nhất + NMS thô (0.75) để loại bỏ vùng nền nhiễu.
    2. **FAM (Feature Aggregation Module):** Dùng **Multi-Head Self-Attention (MSA)** kết hợp điểm tự tin thô (classification score + IoU score) để truyền đặc trưng từ các khung hình rõ nét sang khung hình bị mờ/che khuất.
  * Đạt 87.5% AP50 ở tốc độ > 30 FPS trên ImageNet VID (RTX 2080Ti).
* **Công thức & ký hiệu quan trọng:**
  * $f$: số khung hình lấy mẫu (`f_g`: lấy mẫu toàn cục — global; `f_l`: lấy mẫu cục bộ quanh keyframe — local); $a$: số proposal chọn qua FSM.
  * $P = \{P_1, \dots, P_f\} \in \mathbb{R}^{2 \times fa}$: cặp điểm (classification score & IoU score) từ detector thô giúp tránh đồng nhất hóa đặc trưng.
  * Self-Attention và Multi-Head Attention:
    $$\text{SA}(Z) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right)V, \qquad \text{MSA}(Z) = \text{concat}(\text{SA}_1(Z), \dots, \text{SA}_m(Z))$$

#### 6. UAV-DETR: Efficient End-to-End Object Detection for UAV Imagery (`06_Zhang2025_...2501.01855.pdf`, 7 trang)
* **Tác giả:** Huaxiang Zhang, Hao Zhang, Kai Liu, Zhongxue Gan, Guo-Niu Zhu (2025).
* **Nội dung chính:**
  * Cải tiến **RT-DETR** (end-to-end không cần NMS) riêng cho ảnh UAV có nhiều vật thể nhỏ, bị che khuất bằng 3 module + 1 hàm loss mới:
    1. **MSFF-FE (Multi-Scale Feature Fusion with Frequency Enhancement):** Kết hợp tích chập đa tỉ lệ ($1\times 1$, $3\times 3$, $5\times 5$) và biến đổi **FFT / IFFT** lọc miền tần số (FF module).
    2. **FD (Frequency-focused Downsampling):** Giữ lại chi tiết không gian tần số cao khi giảm kích thước bản đồ đặc trưng.
    3. **SAC (Semantic Alignment and Calibration):** Học độ lệch 2D ($\Delta_1, \Delta_2$) dùng `GridSample` để căn chỉnh hình học giữa các luồng đặc trưng trước khi hợp nhất.
    4. **Inner-SIoU Loss:** Thay GIoU (kém nhạy với vật thể siêu nhỏ) bằng tổ hợp Inner-IoU (dùng hộp phụ mở rộng) + SIoU (góc, khoảng cách, hình dạng).
  * Trên **VisDrone-2019-DET**: UAV-DETR-R18 tăng **AP từ 26.7 → 29.8 (+3.1%)** và **AP50 từ 44.6 → 48.8 (+4.2%)** so với RT-DETR-R18.
* **Công thức & ký hiệu quan trọng:**
  * Miền tần số (FF Module): $x_F = \alpha \cdot \mathcal{F}^{-1}\!\left(\mathcal{F}(\text{Conv}_{1\times 1}(x_{sc})) \cdot \text{Conv}_{1\times 1}(x_{sc})\right) + \beta \cdot x_{sc}$, với $\mathcal{F}, \mathcal{F}^{-1}$ là FFT và IFFT.
  * Căn chỉnh ngữ nghĩa (SAC): $x_{\text{aligned}} = \text{GridSample}(x, \Delta)$ với $\Delta_1, \Delta_2$ là trường offset 2D học được.
  * Hàm mất mát **Inner-SIoU**:
    $$\text{Inner-IoU} = \frac{|B^{\text{inner}} \cap B^{\text{inner}}_{gt}|}{|B^{\text{inner}} \cup B^{\text{inner}}_{gt}|}, \qquad L_{\text{Inner-SIoU}} = L_{\text{SIoU}} + \text{IoU} - \text{Inner-IoU}$$

#### 7. Decoupling Ego-Motion from Target Dynamics via Dual-Interval Motion Cues for UAV Detection (`07_Wang2026_...2605.22605.pdf`, 8 trang)
* **Tác giả:** Liuyang Wang, Feitian Zhang (2026).
* **Nội dung chính:**
  * Giải quyết thách thức lớn nhất của **Video Object Detection trên UAV**: chuyển động tự thân của drone (**ego-motion**), rung lắc camera (**camera jitter**) mà không cần optical flow nặng nề.
  * 3 đóng góp kỹ thuật:
    1. **Global Motion Compensation (GMC) + Dual-Interval Motion Extraction:** Căn chỉnh khung lịch sử gần ($I_{t-1}$, ngắn hạn $k=1$) và xa ($I_{t-5}$, dài hạn $k=5$) về hệ tọa độ khung hiện tại $I_t$ qua ma trận **Homography** $H_{t,t-k}$, tính ảnh sai khác, lọc hình thái học bất đối xứng và lấy giao logic (`AND`) để tạo mặt nạ chuyển động thưa $M$ sạch nhiễu nền và không bị bóng ma (ghosting).
    2. **DIMI (Dual-Interval Motion Injection):** Tiêm mặt nạ chuyển động $M$ vào các tầng FPN ($P_3, P_4, P_5$) của YOLOv8n dưới dạng soft spatial attention $F_{\text{out}} = F(1 + A)$.
    3. **Chiến lược Train–Inference bất đối xứng:** Khi huấn luyện offline dùng **SIFT + RANSAC** độ chính xác cao; khi chạy thực tế trên thiết bị biên dùng **ORB + homography cascading** siêu nhẹ.
  * **Kết quả trên VisDrone-VID** (56 chuỗi train / 24,201 frame; 7 chuỗi val / 2,846 frame): đạt **25.8 AP50** với mô hình chỉ **3.01M tham số**, chạy **75.8 FPS** (detector) và **36.8 FPS end-to-end** (27.17 ms) ngay trên **Jetson Orin Nano**.
* **Công thức & ký hiệu quan trọng:**
  * $I_t, I_{t-1}, I_{t-5}$: khung hình hiện tại, khung ngắn hạn ($k=1$) và khung dài hạn ($k=5$).
  * $H_{t,t-k}$: ma trận homography căn chỉnh khung $t-k$ sang $t$; $\tilde{I}_{t-k} = \mathcal{W}(I_{t-k}, H_{t,t-k})$: khung đã biến đổi phối cảnh (warped).
  * $R_{t-k}$: mặt nạ vùng hợp lệ sau warp; $\Delta_{t,k} = |I_t - \tilde{I}_{t-k}| \odot R_{t-k}$: ảnh sai khác theo thời gian.
  * $\tau_s, \tau_l$ ($\tau_l > \tau_s$): ngưỡng nhị phân hóa ngắn hạn/dài hạn; $D_s, D_l$: mặt nạ chuyển động ngắn/dài; $M$: mặt nạ hợp nhất cuối cùng.
  * `FPS_det` (chỉ tính forward mạng) vs `FPS_e2e` (tính toàn pipeline gồm tiền xử lý, GMC, mạng, NMS).

---

### Nhóm 3: Benchmark & Tập dữ liệu Video Drone/UAV

#### 8. Detection and Tracking Meet Drones Challenge — VisDrone (`08_Zhu2021_...2001.06303.pdf`, 20 trang)
* **Tác giả:** Pengfei Zhu, Longyin Wen, Dawei Du, Xiao Bian, Heng Fan, Qinghua Hu, Haibin Ling (IEEE TPAMI).
* **Nội dung chính:**
  * Giới thiệu bộ benchmark chuẩn lớn nhất về thị giác máy tính trên drone (**VisDrone**): **263 video clips** (179,264 khung hình) + **10,209 ảnh tĩnh**, quay tại 14 thành phố, hơn **2.5 triệu bounding box** cho **10 lớp** (`pedestrian`, `person`, `car`, `van`, `bus`, `truck`, `motor`, `bicycle`, `awning-tricycle`, `tricycle`).
  * Phân tích 4 tác vụ chuẩn: **DET** (ảnh tĩnh), **VID** (video object detection), **SOT** (theo dõi 1 đối tượng), **MOT** (theo dõi đa đối tượng — dùng 5 lớp chính trên 96 clip).
  * Chỉ rõ đặc thù mất cân bằng lớp nghiêm trọng (số lượng `car` gấp hơn 40 lần `awning-tricycle`), tỷ lệ che khuất (occlusion ratio $\alpha$) và cắt cụt biên (truncation ratio).
* **Ký hiệu quan trọng:** `DET`, `VID`, `SOT`, `MOT`; `AP` (`[0.50:0.05:0.95]`), `AP50`, `AP75`, `AR1`, `AR10`, `AR100`, `AR500`; bộ chỉ số CLEAR-MOT (`MOTA`, `MOTP`, `IDF1`, `FAF`, `MT`, `ML`, `FP`, `FN`, `IDS`, `FM`).

#### 9. The Unmanned Aerial Vehicle Benchmark: Object Detection and Tracking — UAVDT (`09_Du2018_...1804.00518.pdf`, 17 trang)
* **Tác giả:** Dawei Du, Yuankai Qi, Hongyang Yu et al. (ECCV 2018).
* **Nội dung chính:**
  * Xây dựng bộ dữ liệu **UAVDT** gồm **100 chuỗi video** (~80,000 khung hình chọn từ 10 giờ bay, độ phân giải $1080\times 540$, 30 FPS), gán nhãn ~0.84 triệu box cho hơn 2,700 phương tiện kèm **14 thuộc tính** (thời tiết: ngày/đêm/sương mù, độ cao bay, góc camera, mức độ che khuất).
  * Đánh giá chuyên sâu ảnh hưởng của mật độ cao, vật thể nhỏ và chuyển động camera lên cả detector (Faster R-CNN, R-FCN, SSD, RON) lẫn tracker (SORT, DeepSORT, MDP, IOUT...). Cho thấy các thuật toán mạnh trên ảnh mặt đất (KITTI) bị sụt giảm mạnh khi lên video drone (ví dụ từ ~70% AP xuống ~34% AP; SORT sụt MOTA mạnh do camera motion).
* **Ký hiệu quan trọng:** `D` (DET), `M` (MOT), `S` (SOT); `IDP`, `IDR`, `IDF1`, `MOTA`, `MOTP`, `MT`, `ML`, `FP`, `FN`, `IDS` (ID Switches), `FM` (Fragmentations).

#### 10. SeaDronesSee: A Maritime Benchmark for Detecting Humans in Open Water (`10_Varga2022_...2105.01922.pdf`, 11 trang)
* **Tác giả:** Leon Amadeus Varga, Benjamin Kiefer, Martin Messmer, Andreas Zell (Univ. of Tuebingen, WACV 2022).
* **Nội dung chính:**
  * Mở rộng bài toán UAV từ đường phố sang **tìm kiếm cứu nạn trên biển (SAR)** với ảnh/video độ phân giải cực cao ($3840\times 2160$ tới $5456\times 3632$ px).
  * Gồm > 54,000 khung hình (MOT: 22 clip, 54,105 frame, 403,192 đối tượng; SOT: 208 clip), bay ở độ cao 5–260 m, góc máy 0–90°, đi kèm đầy đủ **metadata cảm biến** (độ cao, góc gimbal, vận tốc, thời gian) cho từng khung hình.
* **Ký hiệu lớp & đánh giá:** `S` (`swimmer`), `F` (`floater` — người mặc áo phao), `S†` / `F†` (người trên thuyền không/có áo phao), `B` (`boat`), `LJ` (`life jacket`); thước đo `AP`, `AP50`, `AP75`, `AR1`, `AR10`.

#### 11. AU-AIR: A Multi-modal UAV Dataset for Low Altitude Traffic Surveillance (`11_Bozcan2020_...2001.11737.pdf`, 7 trang)
* **Tác giả:** Ilker Bozcan, Erdal Kayacan (ICRA 2020).
* **Nội dung chính:**
  * Thu hẹp khoảng cách giữa Computer Vision và Robotics bằng tập **đa phương thức (multi-modal)**: **8 video** (~2 giờ, $1920\times 1080$ @ 30 FPS, trích 5 fps thành **32,823 khung hình**, **132,034 đối tượng** thuộc **8 lớp**: `person`, `car`, `van`, `truck`, `motorbike`, `bike`, `bus`, `trailer`) đồng bộ hoàn toàn với **dữ liệu bay** (ngày `d`, dấu thời gian `t`, tọa độ GPS, độ cao, vận tốc, IMU).
  * So sánh sự khác biệt phân bố kích thước/góc nhìn giữa ảnh tự nhiên (COCO) và ảnh góc nhìn chim bay (bird-view) của drone; thiết lập baseline bằng các mô hình nhẹ chạy trực tiếp trên UAV (YOLOv3-Tiny, MobileNetv2-SSDLite).
* **Ký hiệu quan trọng:** `mAP` (chuẩn 11 điểm recall tại $\text{IoU} = 0.5$), các thuộc tính telemetry đồng bộ từng frame (`d`, `t`, GPS, altitude, IMU, velocity).

---

### Nhóm 4: Kalman Filter, Truy vết Đa đối tượng (MOT) & Thước đo Giữ ID (`docs/papers/Tracking/`)

#### 12. An Elementary Introduction to Kalman Filtering (`12_Pei2019_...1710.04055.pdf`, 14 trang)
* **Tác giả:** Yan Pei, Swarnendu Biswas, Donald S. Fussell, Keshav Pingali (Communications of the ACM, 2019).
* **Nội dung chính:**
  * Trình bày trực quan và chặt chẽ nền tảng toán học của **bộ lọc Kalman (Kalman Filter)** từ ước lượng vô hướng 1D đến hệ tuyến tính đa chiều cho bài toán bám quỹ đạo trong không gian trạng thái.
  * Giải thích vai trò của chu trình đệ quy **Predict (Dự đoán theo mô hình động học)** và **Update (Hiệu chỉnh bằng phép đo mới từ cảm biến/detector)** trong việc cân bằng bất định giữa dự đoán cũ và nhiễu đo hiện tại.
* **Công thức & ký hiệu quan trọng:**
  * Bước dự đoán (Predict):
    $$\hat{x}_{k|k-1} = F_k \hat{x}_{k-1|k-1} + B_k u_k, \qquad P_{k|k-1} = F_k P_{k-1|k-1} F_k^\top + Q_k$$
  * Bước cập nhật (Update) với hệ số khuếch đại Kalman $K_k$:
    $$K_k = P_{k|k-1} H_k^\top \left(H_k P_{k|k-1} H_k^\top + R_k\right)^{-1}$$
    $$\hat{x}_{k|k} = \hat{x}_{k|k-1} + K_k \left(z_k - H_k \hat{x}_{k|k-1}\right), \qquad P_{k|k} = (I - K_k H_k) P_{k|k-1}$$
    *(trong đó $x$: vector trạng thái, $P$: ma trận hiệp phương sai sai số, $F$: ma trận chuyển trạng thái, $H$: ma trận quan sát, $Q, R$: hiệp phương sai nhiễu quá trình và nhiễu đo, $z_k$: tọa độ box đo được từ detector).*

#### 13. Simple Online and Realtime Tracking — SORT (`13_Bewley2016_...1602.00763.pdf`, 5 trang)
* **Tác giả:** Alex Bewley, Zongyuan Ge, Lionel Ott, Fabio Ramos, Ben Upcroft (ICIP 2016).
* **Nội dung chính:**
  * Thiết lập chuẩn mực **Tracking-by-Detection** thời gian thực: tách biệt hoàn toàn chất lượng detector và bộ liên kết dữ liệu gọn nhẹ chỉ gồm **Kalman Filter** + **thuật toán Hungarian**.
  * Mô hình hóa mỗi quỹ đạo bằng vector trạng thái 7 chiều với giả thiết vận tốc tuyến tính không đổi, tính ma trận chi phí bằng **IoU** giữa box dự đoán của Kalman và box phát hiện ở khung hình kế tiếp, rồi giải bài toán gán tối ưu 1–1 để giữ ID qua các frame.
  * Quản lý vòng đời quỹ đạo bằng ngưỡng xác nhận `min_hits` (tránh tạo ID ảo từ FP đơn lẻ) và `max_age` (xóa quỹ đạo mất dấu quá lâu).
* **Công thức & ký hiệu quan trọng:**
  * Vector trạng thái 7 chiều: $\mathbf{x} = [u, v, s, r, \dot{u}, \dot{v}, \dot{s}]^\top$ (tâm $(u,v)$, diện tích $s$, tỉ lệ khung $r$, cùng đạo hàm vận tốc).
  * `IoU_min` (ngưỡng IoU tối thiểu để chấp nhận ghép cặp), `T_Lost` / `max_age` (số frame tối đa giữ quỹ đạo mất dấu).

#### 14. Simple Online and Realtime Tracking with a Deep Association Metric — DeepSORT (`14_Wojke2017_...1703.07402.pdf`, 5 trang)
* **Tác giả:** Nicolai Wojke, Alex Bewley, Dietrich Paulus (ICIP 2017).
* **Nội dung chính:**
  * Khắc phục điểm yếu lớn nhất của SORT (nhảy ID hàng loạt khi bị che khuất) bằng cách bổ sung **vector đặc trưng ngoại hình Re-ID** từ mạng CNN và chiến lược **Matching Cascade** (ưu tiên ghép các quỹ đạo vừa xuất hiện gần đây trước).
  * Kết hợp đồng thời 2 thước đo khoảng cách: chuyển động (**Mahalanobis distance** trên phân phối dự đoán Kalman) và ngoại hình (**Cosine distance** nhỏ nhất tới kho đặc trưng lịch sử của quỹ đạo).
  * Giảm **~45% số lần nhảy ID (`IDSW`)** so với SORT trên MOT16 trong khi vẫn duy trì tốc độ thời gian thực.
* **Công thức & ký hiệu quan trọng:**
  * Vector trạng thái 8 chiều: $(u, v, \gamma, h, \dot{x}, \dot{y}, \dot{\gamma}, \dot{h})$ với $\gamma$ là tỉ lệ khung, $h$ là chiều cao.
  * Khoảng cách Mahalanobis: $d^{(1)}(i, j) = (d_j - y_i)^\top S_i^{-1} (d_j - y_i)$ (cổng loại trừ theo phân vị $\chi^2$: $t^{(1)} = 9.4877$ cho 4 bậc tự do).
  * Khoảng cách ngoại hình Cosine: $d^{(2)}(i, j) = \min \{1 - r_j^\top r_k^{(i)} \mid r_k^{(i)} \in \mathcal{R}_i\}$.
  * Chi phí kết hợp: $c_{i,j} = \lambda d^{(1)}(i, j) + (1 - \lambda) d^{(2)}(i, j)$.

#### 15. ByteTrack: Multi-Object Tracking by Associating Every Detection Box (`15_Zhang2022_...2110.06864.pdf`, 14 trang)
* **Tác giả:** Yifu Zhang, Peize Sun, Yi Jiang, Dongdong Yu, Fucheng Weng, Zehuan Yuan, Ping Luo, Wenyu Liu, Xinggang Wang (ECCV 2022).
* **Nội dung chính:**
  * Phát hiện nguyên nhân chính gây đứt quỹ đạo và nhảy ID ở các tracker trước là việc **vứt bỏ toàn bộ detection có điểm tin cậy thấp** (trong khi vật thể bị che khuất/mờ chuyển động vẫn có box nhưng điểm `conf` giảm tạm thời).
  * Đề xuất cơ chế ghép cặp **BYTE 2 tầng** chỉ dùng Kalman Filter + IoU (không cần mạng Re-ID):
    1. **Tầng 1:** Ghép các detection điểm cao ($\mathcal{D}_{\text{high}}, \text{score} \ge \tau_{\text{high}}$) với quỹ đạo hiện có.
    2. **Tầng 2:** Lấy các quỹ đạo còn sót lại sau tầng 1 ghép tiếp với các detection điểm thấp ($\mathcal{D}_{\text{low}}, \tau_{\text{low}} \le \text{score} < \tau_{\text{high}}$) để cứu các vật thể đang bị che khuất giữ nguyên ID cũ, trong khi các box điểm thấp không khớp quỹ đạo nào sẽ bị loại bỏ (coi là nền).
  * Đạt 80.3 MOTA, 77.3 IDF1, 63.1 HOTA trên MOT17 ở ~30 FPS.
* **Ký hiệu quan trọng:** $\mathcal{D}_{\text{high}}$, $\mathcal{D}_{\text{low}}$, $\tau_{\text{high}}$, $\tau_{\text{low}}$, $\mathcal{T}_{\text{remain}}$, `track_buffer`.

#### 16. Observation-Centric SORT — OC-SORT (`16_Cao2023_...2203.14360.pdf`, 21 trang)
* **Tác giả:** Jinkun Cao, Jiangmiao Pang, Xinshuo Weng, Rawal Khirodkar, Kris Kitani (CVPR 2023).
* **Nội dung chính:**
  * Phân tích 3 hạn chế cốt lõi của Kalman Filter tiêu chuẩn trong SORT: (1) rất nhạy với nhiễu trạng thái, (2) sai số phương sai tích lũy theo cấp số nhân khi không có quan sát trong lúc bị che khuất, và (3) thiên kiến ước lượng (estimation-centric).
  * Đề xuất 3 cải tiến lấy **quan sát thực làm trung tâm (observation-centric)**, giữ nguyên tính gọn nhẹ không cần Re-ID:
    1. **ORU (Observation-Centric Re-Update):** Khi một quỹ đạo tái xuất hiện sau che khuất, nội suy quỹ đạo ảo giữa 2 quan sát thật trước–sau che khuất để cập nhật ngược lại các tham số Kalman, xóa trôi sai số.
    2. **OCM (Observation-Centric Momentum):** Bổ sung hạng mục nhất quán hướng chuyển động tính từ các quan sát thật vào ma trận chi phí ghép cặp.
    3. **OCR (Observation-Centric Recovery):** Vòng ghép cứu hộ cuối cùng dùng quan sát gần nhất trước khi mất dấu để bắt lại vật thể dừng hoặc đổi hướng đột ngột.
* **Ký hiệu quan trọng:** `ORU`, `OCM`, `OCR`, chi phí ghép $C(\hat{X}, Z) = C_{\text{IoU}}(\hat{X}, Z) + \lambda C_v(\mathcal{Z}, Z, V)$.

#### 17. BoT-SORT: Robust Associations Multi-Pedestrian Tracking (`17_Aharon2022_...2206.14651.pdf`, 13 trang)
* **Tác giả:** Nir Aharon, Roy Orfaig, Ben-Zion Bobrovsky (2022).
* **Nội dung chính:**
  * Kết hợp các điểm mạnh của ByteTrack và DeepSORT đồng thời khắc phục trực tiếp bài toán **camera di chuyển (rất phù hợp UAV/Drone)** bằng 3 cải tiến:
    1. **Cải tiến vector trạng thái Kalman Filter:** Dùng trực tiếp chiều rộng & chiều cao $(x_c, y_c, w, h, \dot{x}_c, \dot{y}_c, \dot{w}, \dot{h})$ thay vì tỉ lệ khung $a = w/h$, giúp ước lượng kích thước box chính xác hơn rõ rệt.
    2. **Camera Motion Compensation (CMC):** Ước lượng phép biến đổi Affine $M_{k-1}^k = [A_{2\times 2} \mid T_{2\times 1}]$ giữa 2 khung hình liên tiếp (bằng sparse optical flow / keypoint matching + RANSAC) để chiếu trạng thái dự đoán Kalman sang hệ tọa độ khung hình mới trước khi ghép cặp — giảm mạnh `IDSW` khi camera quay/rung.
    3. **IoU–ReID Fusion:** Kết hợp khoảng cách Cosine có ngưỡng lọc (`proximity_thresh`, `appearance_thresh`) với IoU bằng toán tử $\min$ an toàn.
  * Được tích hợp sẵn làm tracker mặc định chất lượng cao trong **Ultralytics YOLO11** (`botsort.yaml`).
* **Công thức & ký hiệu quan trọng:**
  * Bù chuyển động camera cho trạng thái & hiệp phương sai Kalman:
    $$\hat{x}'_{k|k-1} = \tilde{M}_{k-1}^k \hat{x}_{k|k-1} + \tilde{T}_{k-1}^k, \qquad P'_{k|k-1} = \tilde{M}_{k-1}^k P_{k|k-1} (\tilde{M}_{k-1}^k)^\top$$
  * Hợp nhất chi phí IoU–ReID: $C_{i,j} = \min\!\left(d_{i,j}^{\text{iou}},\; \hat{d}_{i,j}^{\text{cos}}\right)$.

#### 18. HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking (`18_Luiten2021_...2009.07736.pdf`, 28 trang)
* **Tác giả:** Jonathon Luiten, Aljosa Osep, Patrick Dendorfer, Philip Torr, Andreas Geiger, Laura Leal-Taixé, Bastian Leibe (IJCV 2021).
* **Nội dung chính:**
  * Chứng minh các thước đo cũ bị mất cân bằng: **`MOTA`** thiên lệch mạnh về lỗi phát hiện (coi nhẹ `IDSW`), còn **`IDF1`** lại thiên lệch quá mức về liên kết ID.
  * Đề xuất thước đo chuẩn hiện đại **HOTA (Higher Order Tracking Accuracy)** là trung bình nhân giữa **DetA** (độ chính xác phát hiện) và **AssA** (độ chính xác liên kết giữ ID), tích phân trên dải ngưỡng định vị $\alpha \in [0.05, 0.95]$ và bổ sung **LocA** (độ chính xác định vị).
  * Cho phép phân tích nguyên nhân sâu tới 5 trục độc lập: `DetRe`, `DetPr`, `AssRe`, `AssPr`, `LocA`.
* **Công thức & ký hiệu quan trọng:**
  * Trung bình nhân phát hiện & liên kết tại ngưỡng $\alpha$:
    $$\text{HOTA}_\alpha = \sqrt{\text{DetA}_\alpha \cdot \text{AssA}_\alpha} = \sqrt{\frac{\sum_{c \in \text{TP}_\alpha} \mathcal{A}(c)}{|\text{TP}_\alpha| + |\text{FN}_\alpha| + |\text{FP}_\alpha|}}$$
  * Điểm liên kết (Association IoU) của mỗi cặp khớp $c$:
    $$\mathcal{A}(c) = \frac{|\text{TPA}(c)|}{|\text{TPA}(c)| + |\text{FNA}(c)| + |\text{FPA}(c)|}$$
    *(trong đó `TPA`: cùng cặp `(gtID, prID)` xuyên suốt video; `FNA`: cùng `gtID` nhưng gán sang `prID` khác hoặc bỏ sót; `FPA`: cùng `prID` nhưng gán sang `gtID` khác hoặc báo nhầm).*

---

## Phần II — Bảng tra cứu nhanh các ký hiệu quan trọng xuyên suốt 18 bài báo

### 1. Ký hiệu đánh giá Object Detection (Ảnh & Video)
| Ký hiệu | Tên đầy đủ | Ý nghĩa ngắn gọn |
| :--- | :--- | :--- |
| **GT** | Ground Truth | Nhãn đáp án thật do con người gán (tọa độ box + lớp + ID) |
| **IoU** | Intersection over Union | Tỉ lệ giao trên hợp giữa box dự đoán và box GT: $\|B_p \cap B_{gt}\| / \|B_p \cup B_{gt}\|$ |
| **GIoU / SIoU / Inner-IoU** | Các hàm mất mát mở rộng của IoU | Bổ sung phạt khoảng cách, góc, tỉ lệ hình dạng và hộp phụ (rất quan trọng cho vật thể siêu nhỏ trên UAV) |
| **TP / FP / FN** | True Positive / False Positive / False Negative | Đoán đúng / Báo nhầm (nền, lệch box, trùng box) / Bỏ sót vật thể thật |
| **AP / mAP** | Average Precision / mean AP | Diện tích dưới đường cong Precision–Recall, lấy trung bình qua các lớp (chuẩn COCO/VisDrone: trung bình 10 ngưỡng IoU từ `0.50` đến `0.95`, bước `0.05`) |
| **AP50 / AP75** | AP tại IoU = 0.50 / 0.75 | Độ chính xác ở ngưỡng chồng lấp lỏng (0.50) và chặt (0.75) |
| **AP_S / AP_M / AP_L** | AP theo kích thước vật thể | Nhỏ ($< 32^2$ px — trọng tâm bài toán UAV), trung bình ($32^2$–$96^2$ px), lớn ($> 96^2$ px) |
| **AR1 / AR10 / AR100 / AR500** | Average Recall @ max dets | Độ phủ trung bình khi cho phép tối đa 1, 10, 100 hoặc 500 dự đoán/ảnh (VisDrone dùng tới `AR500` vì cảnh drone rất đông vật thể) |
| **GT Cardinality / $E_{\text{card}}$** | Lực lượng tập GT / Sai số đếm | Tổng số vật thể thật trong frame ($|G| = \text{TP} + \text{FN}$) và độ lệch số lượng dự đoán so với thực tế |
| **FPS / FPS_det / FPS_e2e** | Frames Per Second | Tốc độ xử lý khung hình/giây (riêng mạng vs. toàn pipeline gồm tiền xử lý/GMC/NMS) |

### 2. Ký hiệu đánh giá Multi-Object Tracking trên Video (HOTA, VisDrone-MOT, UAVDT)
| Ký hiệu | Tên đầy đủ | Ý nghĩa ngắn gọn |
| :--- | :--- | :--- |
| **HOTA** | Higher Order Tracking Accuracy | Thước đo MOT cân bằng hiện đại nhất: $\sqrt{\text{DetA} \cdot \text{AssA}}$ trung bình theo ngưỡng $\alpha$ |
| **DetA / DetRe / DetPr** | Detection Accuracy / Recall / Precision | Thành phần đo chất lượng phát hiện trong HOTA |
| **AssA / AssRe / AssPr** | Association Accuracy / Recall / Precision | Thành phần đo chất lượng giữ nhất quán ID trong HOTA (tính qua `TPA`, `FNA`, `FPA`) |
| **LocA** | Localization Accuracy | Độ chính xác định vị khung bao trung bình qua các ngưỡng $\alpha$ |
| **MOTA** | Multiple Object Tracking Accuracy | Độ chính xác theo dõi tổng hợp từ 3 lỗi: $1 - \frac{\sum(\text{FN} + \text{FP} + \text{IDS})}{\sum \text{GT}}$ |
| **MOTP** | Multiple Object Tracking Precision | Độ chính xác định vị trung bình (IoU hoặc khoảng cách) trên các cặp TP |
| **IDP / IDR / IDF1** | Identification Precision / Recall / F1 | Đo khả năng giữ đúng định danh ID nhất quán xuyên suốt toàn bộ video |
| **IDS** *(hay IDSW)* | ID Switches | Số lần một vật thể thật bị nhảy/đổi sang số ID khác (`#1 → #3/#4`) |
| **FM** *(hay Frag / TF)* | Fragmentations / Track Fragmentation | Số lần quỹ đạo một vật thể bị đứt đoạn (mất dấu tạm thời rồi mới bắt lại) |
| **MT / PT / ML** | Mostly Tracked / Partially Tracked / Mostly Lost | Tỉ lệ quỹ đạo thật được bám $\ge 80\%$ / $20\text{–}80\%$ / $< 20\%$ thời gian xuất hiện |
| **FAF** | False Alarms per Frame | Số lượng báo nhầm (FP) trung bình trên mỗi khung hình |

### 3. Ký hiệu mô hình & thuật toán đặc thù cho UAV Video
| Ký hiệu | Xuất hiện trong bài | Ý nghĩa |
| :--- | :--- | :--- |
| **NMS** | Zou2023, SAHI, YOLOV | Non-Maximum Suppression — lọc các box trùng lặp |
| **$\emptyset$, $\hat{\sigma}$, $\mathfrak{S}_N$** | DETR | Lớp nền "không có vật thể", phép ghép cặp tối ưu Hungarian trong tập hoán vị |
| **SimOTA ($c_{ij}, L^{\text{cls}}, L^{\text{reg}}$)** | YOLOX | Gán nhãn động tối ưu dựa trên tổng chi phí phân loại và hồi quy |
| **SF / SAHI / FI / PO ($T_m, T_d$)** | SAHI | Tinh chỉnh & suy luận cắt lát ảnh để phát hiện vật thể siêu nhỏ |
| **FSM / FAM / MSA ($f_g, f_l, a$)** | YOLOV | Chọn lọc đặc trưng ứng viên & tổng hợp đặc trưng đa khung hình bằng Multi-Head Self-Attention |
| **MSFF-FE / FD / SAC / FFT ($\Delta_1, \Delta_2$)** | UAV-DETR | Hợp nhất đa tỉ lệ tăng cường miền tần số, giảm mẫu bảo toàn tần số cao và căn chỉnh đặc trưng bằng offset 2D |
| **GMC / DIMI ($H_{t,t-k}, \tilde{I}_{t-k}, M, \tau_s, \tau_l$)** | Wang2026 | Bù chuyển động toàn cục bằng Homography và tiêm mặt nạ chuyển động 2 khoảng thời gian vào FPN |
| **Kalman Filter ($x, P, F, H, Q, R, K$)** | Pei2019, SORT | Bộ lọc tuyến tính đệ quy Predict–Update ước lượng vị trí/vận tốc vật thể ở khung hình kế tiếp |
| **Mahalanobis / Cosine Re-ID / Cascade** | DeepSORT | Ghép cặp kết hợp cổng chuyển động Kalman và đặc trưng ngoại hình Re-ID để chống nhảy ID sau che khuất |
| **BYTE ($\mathcal{D}_{\text{high}}, \mathcal{D}_{\text{low}}$)** | ByteTrack | Ghép cặp 2 tầng tận dụng cả box độ tin cậy thấp để giữ ID khi bị che khuất/mờ chuyển động |
| **ORU / OCM / OCR** | OC-SORT | Cập nhật lại Kalman theo quan sát thật, thêm hướng chuyển động và cứu hộ quỹ đạo phi tuyến |
| **CMC ($\tilde{M}_{k-1}^k, \tilde{T}_{k-1}^k$)** | BoT-SORT | Bù chuyển động camera lên vector trạng thái & hiệp phương sai Kalman — trọng yếu cho camera UAV |
