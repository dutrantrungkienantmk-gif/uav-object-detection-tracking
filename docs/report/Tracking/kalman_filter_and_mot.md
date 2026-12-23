# Báo cáo Chuyên đề: Bộ lọc Kalman (Kalman Filter) và Các Giải pháp Truy vết Giữ Nhất quán ID trên Video UAV/Camera

Tài liệu hệ thống hóa cơ sở toán học của **Kalman Filter** và các thuật toán **Truy vết đa đối tượng (Multi-Object Tracking — MOT)** theo trường phái *Tracking-by-Detection*, dựa trên 7 bài báo gốc trong `docs/papers/Tracking/` (`12`–`18`).

---

## 1. Đặt vấn đề: Tại sao chạy Detector đơn lẻ trên video lại bị nhảy ID?

Một bộ phát hiện đối tượng đơn khung hình (như YOLO11, YOLOX hay UAV-DETR) xử lý từng khung hình $I_1, I_2, \dots, I_T$ hoàn toàn **độc lập nhau**:
- Ở khung hình $t = 1$, detector chỉ xuất ra một danh sách không có trí nhớ về quá khứ, ví dụ `[box_A, box_B, box_C]`. Nếu đánh số theo thứ tự danh sách, chiếc xe A tạm gọi là `#1`.
- Sang khung hình $t = 2$, chỉ cần một chiếc xe mới xuất hiện ở góc ảnh, hoặc điểm tin cậy (`conf`) của xe A tụt nhẹ làm thay đổi thứ tự sắp xếp sau NMS, xe A sẽ lập tức bị đánh số thành `#3`, `#4` hoặc `#N`.
- Trong các bài toán thực tế trên camera giám sát và UAV (đếm lưu lượng xe, ước lượng vận tốc, bám mục tiêu liên tục), hiện tượng nhảy định danh (**ID Switch — `IDSW`**) làm sai lệch hoàn toàn số lượng đối tượng duy nhất và phá vỡ quỹ đạo chuyển động.

**Mục tiêu của Multi-Object Tracking (MOT):** Liên kết các bounding box phát hiện qua từng khung hình sao cho cùng một đối tượng vật lý giữ nguyên đúng một định danh duy nhất (`#1` ở frame 1 → `#1` ở frame 2 → ... → `#1` ở frame $T$), kể cả khi bị rung lắc camera, mờ chuyển động hoặc bị che khuất tạm thời.

---

## 2. Cơ sở toán học của Bộ lọc Kalman (Kalman Filter)

*Tham chiếu: Pei et al. (`docs/papers/Tracking/12_Pei2019_Elementary_Introduction_Kalman_Filtering_1710.04055.pdf`).*

### 2.1. Biểu diễn trạng thái đối tượng (State-Space Representation)
Mỗi đối tượng đang được theo dõi (gọi là một **track**) được mô hình hóa bằng một vector trạng thái ẩn $\mathbf{x}_k$ tại thời điểm $k$ kèm theo ma trận hiệp phương sai sai số $P_k$ biểu thị độ bất định của ước lượng:

- **Trong SORT (`13_Bewley2016` — vector 7 chiều):**
  $$\mathbf{x} = \begin{bmatrix} u & v & s & r & \dot{u} & \dot{v} & \dot{s} \end{bmatrix}^\top$$
  với $(u, v)$ là tâm box, $s = w \cdot h$ là diện tích, $r = w / h$ là tỉ lệ khung (giả thiết không đổi) và $(\dot{u}, \dot{v}, \dot{s})$ là vận tốc tương ứng.
- **Trong BoT-SORT (`17_Aharon2022` — vector 8 chiều, khuyến nghị cho UAV):**
  $$\mathbf{x} = \begin{bmatrix} x_c & y_c & w & h & \dot{x}_c & \dot{y}_c & \dot{w} & \dot{h} \end{bmatrix}^\top$$
  Ước lượng trực tiếp chiều rộng $w$ và chiều cao $h$ giúp tránh sai lệch hình học khi góc nhìn drone thay đổi độ cao hoặc xe rẽ hướng.

### 2.2. Mô hình hệ tuyến tính với giả thiết vận tốc không đổi (Constant Velocity Model)
Trong khoảng thời gian rất ngắn giữa 2 khung hình liên tiếp ($\Delta t = 1$ frame tại 30 FPS $\approx 33.3\text{ ms}$), chuyển động của vật thể được xấp xỉ tuyến tính:
$$\mathbf{x}_k = F \mathbf{x}_{k-1} + \mathbf{w}_k, \qquad \mathbf{w}_k \sim \mathcal{N}(\mathbf{0}, Q)$$
$$\mathbf{z}_k = H \mathbf{x}_k + \mathbf{v}_k, \qquad \mathbf{v}_k \sim \mathcal{N}(\mathbf{0}, R)$$

Trong đó:
- $F \in \mathbb{R}^{8\times 8}$ là **ma trận chuyển trạng thái** (ví dụ $x_{c,k} = x_{c,k-1} + \dot{x}_{c,k-1} \cdot \Delta t$).
- $\mathbf{z}_k = [x_c, y_c, w, h]^\top$ là **vector quan sát (measurement)** lấy trực tiếp từ bounding box của YOLO11 ở frame $k$.
- $H = [I_{4\times 4} \mid \mathbf{0}_{4\times 4}]$ là **ma trận quan sát** ánh xạ từ không gian trạng thái 8D về tọa độ box 4D.
- $Q$ là **hiệp phương sai nhiễu quá trình** (độ bất định do vật thể tăng tốc, phanh gấp hoặc đổi hướng).
- $R$ là **hiệp phương sai nhiễu đo** (sai số định vị bounding box của detector).

### 2.3. Chu trình đệ quy 2 bước: Predict (Dự đoán) & Update (Cập nhật)

#### Bước 1 — Dự đoán (Time Update / Predict)
Trước khi đọc kết quả detector ở frame $k$, Kalman Filter dự đoán vị trí mà quỹ đạo `#1` **lẽ ra sẽ xuất hiện** ở frame $k$:
$$\hat{\mathbf{x}}_{k|k-1} = F \hat{\mathbf{x}}_{k-1|k-1}$$
$$P_{k|k-1} = F P_{k-1|k-1} F^\top + Q$$
*Ý nghĩa:* Tâm box dịch chuyển theo vận tốc cũ; độ bất định $P_{k|k-1}$ tăng thêm một lượng $Q$ vì chưa có quan sát mới.

#### Bước 2 — Cập nhật (Measurement Update / Correct)
Sau khi ghép cặp được quỹ đạo `#1` với một box detector $\mathbf{z}_k$ ở frame $k$, Kalman Filter tính **độ lệch dự đoán (innovation)** $\mathbf{y}_k = \mathbf{z}_k - H \hat{\mathbf{x}}_{k|k-1}$ và **hệ số khuếch đại Kalman (Kalman Gain)** $K_k$:
$$S_k = H P_{k|k-1} H^\top + R$$
$$K_k = P_{k|k-1} H^\top S_k^{-1}$$
$$\hat{\mathbf{x}}_{k|k} = \hat{\mathbf{x}}_{k|k-1} + K_k \left(\mathbf{z}_k - H \hat{\mathbf{x}}_{k|k-1}\right)$$
$$P_{k|k} = (I - K_k H) P_{k|k-1}$$

*Trực giác quan trọng về $K_k$:*
- Nếu detector định vị rất chính xác ($R$ nhỏ) → $K_k$ tiến về $1$ → bộ lọc **tin nhiều vào box detector mới** và cập nhật lại vận tốc ngay.
- Nếu detector nhiễu mạnh hoặc box bị giật ($R$ lớn) → $K_k$ nhỏ → bộ lọc **tin nhiều vào quỹ đạo mượt mà từ quá khứ**, giúp chống rung box.

---

## 3. Luồng xử lý Tracking-by-Detection cho UAV & Ví dụ giữ ID `#1 → #1`

### 3.1. Sơ đồ luồng xử lý chuẩn (tích hợp Bù chuyển động camera UAV)

```mermaid
flowchart TD
    A["Frame k tu camera UAV"] --> B["Detector YOLO11 -> Tap box D_high va D_low"]
    C["Cac quy dao dang theo doi o frame k-1 (#1, #2, ...)"] --> D["Kalman Predict: Du doan vi tri tai frame k"]
    D --> E["CMC (Camera Motion Compensation): Dich chuyen trang thai theo chuyen dong nen UAV"]
    B --> F["Tang 1: Tinh chi phi (IoU + ReID/Mahalanobis) & Ghep Hungarian voi D_high"]
    E --> F
    F --> G["Cap nhat Kalman Update cho cac track khop -> Giu nguyen ID cu (#1 -> #1)"]
    F --> H["Tang 2 (ByteTrack): Lay track chua khop ghep tiep voi D_low (box bi mo/che khuat)"]
    H --> G
    H --> I["Track van mat dau -> Giu trong track_buffer (max_age = 30 frame), chua xoa ID"]
    F --> J["Box D_high moi chua khop track nao -> Khoi tao ID moi sau min_hits frame"]
```

### 3.2. Ví dụ số từng bước: Tại sao xe `#1` ở frame 1 vẫn là `#1` ở frame 2, 3, 4?

Giả sử một chiếc ô tô (`car`) di chuyển sang phải khoảng $+10\text{ px/frame}$:

1. **Frame 1 (Khởi tạo):**
   - YOLO phát hiện 1 box ở tọa độ tâm $(100, 200)$, kích thước $60 \times 40$.
   - Tracker cấp định danh **`ID = #1`** và khởi tạo Kalman Filter: $\hat{\mathbf{x}}_1 = [100, 200, 60, 40, 0, 0, 0, 0]^\top$.
2. **Frame 2 (Duy trì `#1 → #1` dù thứ tự box từ YOLO thay đổi):**
   - YOLO trả về 2 box: `Box_0` ở $(500, 300)$ (xe mới vào khung, `conf=0.92`) và `Box_1` ở $(110, 200)$ (`conf=0.81`).
   - Kalman Predict dự đoán `#1` ở quanh $(100, 200)$.
   - Ma trận IoU giữa track `#1` với `[Box_0, Box_1]` cho kết quả: $\text{IoU}(\#1, \text{Box\_0}) = 0.00$, $\text{IoU}(\#1, \text{Box\_1}) = 0.71 > 0.30$.
   - Thuật toán **Hungarian** ghép cặp 1–1 tối ưu: `Box_1` nhận lại đúng **`ID = #1`** (dù nó nằm ở vị trí thứ 2 trong danh sách đầu ra YOLO!). Kalman Update cập nhật vận tốc của `#1` thành $\dot{x}_c \approx +10\text{ px/frame}$. Còn `Box_0` không khớp track nào nên được cấp `ID = #2`.
3. **Frame 3 (Xe `#1` bị tán cây che khuất một phần — điểm `conf` tụt xuống `0.18`):**
   - Nếu chỉ dùng ngưỡng cứng `conf >= 0.25`, xe `#1` bị mất box (FN).
   - **Với ByteTrack / BoT-SORT:** Kalman Predict tự dịch vị trí dự kiến của `#1` sang $(120, 200)$. Ở **Tầng 2**, box điểm thấp (`conf=0.18`) tại $(121, 200)$ có $\text{IoU} = 0.92$ với dự đoán của `#1` → **vẫn nối trúng `ID = #1`**!
   - Nếu xe `#1` bị che khuất **hoàn toàn** (không có bất kỳ box nào), tracker **không xóa `#1` ngay** mà giữ trạng thái dự đoán trong bộ đệm **`track_buffer`** (thường 30 frame $\approx 1$ giây).
4. **Frame 4 (Xe `#1` đi ra khỏi tán cây tại $(130, 200)$):**
   - Kalman Filter đã tiếp tục dự đoán vị trí `#1` dịch từ $(120, 200) \to (130, 200)$ trong thời gian bị che khuất.
   - Khi YOLO phát hiện lại xe ở $(130, 200)$, box mới khớp ngay với vị trí dự đoán của track `#1` đang chờ trong `track_buffer` → **giữ trọn vẹn `ID = #1`**, không bị nhảy thành `#3` hay `#4`.

---

## 4. So sánh 5 Giải pháp Truy vết Đa đối tượng (MOT) dựa trên Kalman Filter

| Thuật toán | Bài báo (`docs/papers/Tracking/`) | Mô hình Kalman & Cơ chế ghép cặp | Điểm mạnh cốt lõi | Hạn chế & Mức độ phù hợp cho UAV |
| :--- | :--- | :--- | :--- | :--- |
| **SORT** | `13_Bewley2016` (ICIP 2016) | KF 7D + Hungarian theo **IoU** | Siêu nhẹ, tốc độ tracker >200 FPS, dễ cài đặt làm mốc đối chiếu | `IDSW` cao khi che khuất hoặc khi drone xoay/nghiêng camera |
| **DeepSORT** | `14_Wojke2017` (ICIP 2017) | KF 8D + **Mahalanobis** + **Re-ID Cosine** + Matching Cascade | Giảm ~45% `IDSW` sau che khuất dài nhờ nhận dạng ngoại hình | Tốn thêm chi phí mạng Re-ID; vật thể UAV `<32×32` px rất mờ nên Re-ID kém ổn định |
| **ByteTrack** | `15_Zhang2022` (ECCV 2022) | KF + **Ghép 2 tầng (`D_high` → `D_low`)** | Rất nhanh, giữ ID rất tốt khi mờ chuyển động/che khuất 1 phần, không cần Re-ID | Thiếu bù chuyển động camera (CMC) khi UAV đảo góc bay nhanh |
| **OC-SORT** | `16_Cao2023` (CVPR 2023) | KF lấy **quan sát làm trung tâm** (`ORU`, `OCM`, `OCR`) | Xóa sai số tích lũy Kalman khi vật thể đổi hướng phi tuyến hoặc che khuất lâu | Tốt cho chuyển động phức tạp; nên kết hợp thêm CMC khi camera rung lắc mạnh |
| **BoT-SORT** | `17_Aharon2022` (2022) | KF 8D `[xc,yc,w,h,...]` + **CMC (bù chuyển động camera)** + ByteTrack 2 tầng + tùy chọn Re-ID | **Tối ưu nhất cho video UAV/Drone**, chống nhảy ID hàng loạt khi camera di chuyển; tích hợp sẵn trong Ultralytics YOLO11 | Bước CMC tốn thêm vài ms/frame (nên dùng `gmc_method: sparseOptFlow` để cân bằng FPS) |

### Vì sao Camera Motion Compensation (CMC) đặc biệt quan trọng trên UAV?
Khác với camera giao thông gắn cố định trên cột, **camera trên drone bay và rung liên tục**. Khi drone xoay góc chỉ $2^\circ$, toàn bộ khung hình 4K (`3840×2160`) có thể dịch chuyển $50\text{–}100\text{ px}$ chỉ trong 1 frame — lớn hơn cả kích thước một chiếc xe (`30×30 px`)! Khi đó, dự đoán vị trí của Kalman Filter (chỉ tính vận tốc tương đối của xe) sẽ có `IoU = 0` với box mới, khiến **toàn bộ xe trên khung hình đồng loạt nhảy ID**.

**BoT-SORT (`17_Aharon2022`)** giải quyết triệt để bằng cách ước lượng ma trận biến đổi Affine $M_{k-1}^k = [A_{2\times 2} \mid T_{2\times 1}]$ giữa nền của frame $k-1$ và frame $k$ (dùng *sparse optical flow + RANSAC*), rồi chiếu toàn bộ trạng thái và hiệp phương sai Kalman sang hệ tọa độ khung hình mới trước khi ghép cặp:
$$\hat{\mathbf{x}}'_{k|k-1} = \tilde{M}_{k-1}^k \hat{\mathbf{x}}_{k|k-1} + \tilde{T}_{k-1}^k, \qquad P'_{k|k-1} = \tilde{M}_{k-1}^k P_{k|k-1} (\tilde{M}_{k-1}^k)^\top$$

---

## 5. Bộ chỉ số đánh giá chất lượng giữ ID & Bám vết (MOT Metrics)

*Tham chiếu: Luiten et al. (`docs/papers/Tracking/18_Luiten2021_HOTA_Higher_Order_Tracking_Accuracy_2009.07736.pdf`), Zhu et al. (`docs/papers/Detection/08_Zhu2021_VisDrone_Detection_Tracking_TPAMI_2001.06303.pdf`).*

Khi đánh giá tracker trên chuỗi VisDrone-VID (vốn đã có sẵn `target_id` thật ở cột thứ 2 trong file GT `.txt`), cần báo cáo đầy đủ:

| Chỉ số | Công thức / Định nghĩa | Đo lường khía cạnh nào? |
| :--- | :--- | :--- |
| **`HOTA`** *(khuyến nghị chính)* | $\text{HOTA}_\alpha = \sqrt{\text{DetA}_\alpha \cdot \text{AssA}_\alpha}$ (tích phân $\alpha \in [0.05, 0.95]$) | Cân bằng công bằng giữa phát hiện (`DetA`) và liên kết giữ ID (`AssA`) |
| **`DetA` / `AssA` / `LocA`** | Thành phần phân rã của HOTA | Chẩn đoán lỗi đến từ **Detector yếu** (`DetA` thấp) hay **Tracker hay nhảy ID** (`AssA` thấp) |
| **`IDSW`** *(hay `IDS`)* | Tổng số lần 1 đối tượng GT đổi sang ID khác | **Đo trực tiếp lỗi nhảy ID `#1 → #3/#4`** (càng gần `0` càng tốt) |
| **`IDF1`** (`IDP`, `IDR`) | $\frac{2\cdot\text{IDTP}}{2\cdot\text{IDTP} + \text{IDFP} + \text{IDFN}}$ | Tỷ lệ duy trì **cùng một ID duy nhất** xuyên suốt toàn bộ video |
| **`MOTA` / `MOTP`** | $\text{MOTA} = 1 - \frac{\sum(\text{FN}+\text{FP}+\text{IDSW})}{\sum \text{GT}}$ | Chuẩn CLEAR-MOT cổ điển của VisDrone-MOT và UAVDT |
| **`Frag` (`FM`) / `MT` / `ML`** | Số lần đứt quỹ đạo; tỷ lệ bám $\ge 80\%$ / $< 20\%$ thời gian sống | Độ liền mạch và bền vững của quỹ đạo theo thời gian |

---

## 6. Khuyến nghị tích hợp vào Hệ thống

1. **Giai đoạn 1 (Benchmark Tracker ngay trên YOLO11m):** Tận dụng cột `target_id` có sẵn trong `uav0000268_05773_v.txt` để so sánh trực tiếp **ByteTrack** (`bytetrack.yaml`) vs **BoT-SORT có CMC** (`botsort.yaml`, `gmc_method: sparseOptFlow`, `track_buffer: 30`, `track_high_thresh: 0.25`, `track_low_thresh: 0.10`).
2. **Giai đoạn 2 (Khắc phục nguyên nhân gốc của FN trên 4K):** Theo phân tích HOTA, tracker mạnh đến đâu cũng bị giới hạn bởi `DetA` của detector. Do đó cần kết hợp nâng `Recall` vật thể nhỏ (fine-tune VisDrone-VID + SAHI/P2 head) với **BoT-SORT (CMC)** để tối ưu đồng thời cả `DetA` lẫn `AssA`.
3. **Lưu ý Re-ID trên UAV:** Với ảnh drone có nhiều vật thể nhỏ `<32×32 px`, nên so sánh ablation giữa **BoT-SORT không Re-ID (`with_reid: False`, nhanh, ít nhiễu)** và **BoT-SORT có Re-ID (`with_reid: True`)** để chứng minh lựa chọn tối ưu giữa `IDF1/IDSW` và `FPS_e2e`.
