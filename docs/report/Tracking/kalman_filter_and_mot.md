# Chuyên đề: Bộ lọc Kalman & Bám vết Giữ ID (`#1 → #1`) trên Video UAV

Tài liệu tóm tắt cơ sở toán học của **Kalman Filter** và so sánh các thuật toán **Multi-Object Tracking (MOT)** theo hướng *Tracking-by-Detection*, tham chiếu 7 bài báo trong `docs/papers/Tracking/` (`12`–`18`).

---

## 1. Vì sao chạy Detector đơn lẻ lại bị nhảy ID?

Detector đơn khung hình (YOLO11, YOLOX, UAV-DETR) xử lý từng frame $I_1, I_2, \dots, I_T$ độc lập nhau và không nhớ frame trước:
- Ở frame 1, detector trả về danh sách `[box_A, box_B, box_C]`; xe A tình cờ đứng đầu nên mang số `#1`.
- Sang frame 2, chỉ cần có xe mới vào khung hoặc `conf` của xe A đổi nhẹ khiến thứ tự sau NMS thay đổi, xe A lập tức biến thành `#3` hoặc `#4`.
- Lỗi nhảy ID (**ID Switch - `IDSW`**) làm đếm trùng phương tiện và đứt quỹ đạo di chuyển.

**Mục tiêu của MOT:** nối các box giữa các frame liên tiếp sao cho mỗi vật thể giữ nguyên đúng 1 ID (`#1` ở frame 1 → `#1` ở frame $T$), kể cả khi drone rung lắc hoặc vật bị che khuất vài khung hình.

---

## 2. Cơ sở toán học của Kalman Filter

*Tham chiếu: Pei et al. (`docs/papers/Tracking/12_Pei2019_Elementary_Introduction_Kalman_Filtering_1710.04055.pdf`).*

### 2.1 Vector trạng thái của một track
Mỗi vật thể đang bám được lưu bằng vector trạng thái $\mathbf{x}_k$ và ma trận hiệp phương sai sai số $P_k$:
- **SORT (7 chiều):** $\mathbf{x} = [u, v, s, r, \dot{u}, \dot{v}, \dot{s}]^\top$ - tâm $(u,v)$, diện tích $s=wh$, tỉ lệ $r=w/h$ (coi như không đổi) và vận tốc.
- **BoT-SORT (8 chiều, phù hợp cho UAV):** $\mathbf{x} = [x_c, y_c, w, h, \dot{x}_c, \dot{y}_c, \dot{w}, \dot{h}]^\top$ - ước lượng trực tiếp cả $w$ và $h$ nên ít lệch khung khi drone đổi độ cao.

### 2.2 Mô hình vận tốc không đổi
Giữa 2 frame liên tiếp ở 30 FPS ($\Delta t \approx 33.3\text{ ms}$), chuyển động của vật thể có thể xấp xỉ tuyến tính:
$$\mathbf{x}_k = F \mathbf{x}_{k-1} + \mathbf{w}_k \quad (\mathbf{w}_k \sim \mathcal{N}(\mathbf{0}, Q)), \qquad \mathbf{z}_k = H \mathbf{x}_k + \mathbf{v}_k \quad (\mathbf{v}_k \sim \mathcal{N}(\mathbf{0}, R))$$
Trong đó: $F$ là ma trận chuyển trạng thái (ví dụ $x_{c,k} = x_{c,k-1} + \dot{x}_{c,k-1}\Delta t$), $\mathbf{z}_k = [x_c, y_c, w, h]^\top$ là box đo từ YOLO, $H = [I_{4\times 4} \mid \mathbf{0}_{4\times 4}]$, $Q$ là nhiễu chuyển động (tăng tốc/rẽ), $R$ là nhiễu định vị của detector.

### 2.3 Hai bước lặp mỗi khung hình

1. **Predict (Dự đoán trước khi có box mới):**
   $$\hat{\mathbf{x}}_{k|k-1} = F \hat{\mathbf{x}}_{k-1|k-1}, \qquad P_{k|k-1} = F P_{k-1|k-1} F^\top + Q$$
   Dịch khung theo vận tốc cũ; độ bất định $P$ tăng thêm $Q$.

2. **Update (Cập nhật sau khi ghép trúng box $\mathbf{z}_k$):**
   $$S_k = H P_{k|k-1} H^\top + R, \qquad K_k = P_{k|k-1} H^\top S_k^{-1}$$
   $$\hat{\mathbf{x}}_{k|k} = \hat{\mathbf{x}}_{k|k-1} + K_k \left(\mathbf{z}_k - H \hat{\mathbf{x}}_{k|k-1}\right), \qquad P_{k|k} = (I - K_k H) P_{k|k-1}$$
   - Detector chính xác ($R$ nhỏ) → $K_k$ gần `1` → tin box mới nhiều hơn.
   - Detector giật/nhiễu ($R$ lớn) → $K_k$ nhỏ → tin quỹ đạo cũ nhiều hơn để làm mượt box.

---

## 3. Luồng xử lý & ví dụ giữ ID `#1 → #1`

```mermaid
flowchart TD
    A["Frame k từ UAV"] --> B["Detector YOLO11 -> Box điểm cao D_high và điểm thấp D_low"]
    C["Track đang bám ở frame k-1 (#1, #2, ...)"] --> D["Kalman Predict: dự đoán vị trí ở frame k"]
    D --> E["CMC: bù chuyển động nền của drone"]
    B --> F["Tầng 1: Ghép Hungarian với D_high (IoU / Mahalanobis / Re-ID)"]
    E --> F
    F --> G["Kalman Update -> giữ nguyên ID cũ (#1 -> #1)"]
    F --> H["Tầng 2 (ByteTrack): Track chưa khớp ghép tiếp với D_low"]
    H --> G
    H --> I["Track vẫn mất dấu -> giữ trong track_buffer (30 frame), chưa xóa"]
    F --> J["Box D_high mới chưa khớp -> tạo ID mới sau min_hits frame"]
```

### Ví dụ minh họa từng bước
Giả sử một xe ô tô đi sang phải `+10 px/frame`:
1. **Frame 1:** YOLO thấy 1 box tại tâm `(100, 200)`, cỡ `60×40` → cấp **`ID #1`**, khởi tạo $\hat{\mathbf{x}}_1 = [100, 200, 60, 40, 0, 0, 0, 0]^\top$.
2. **Frame 2:** YOLO trả về 2 box: `Box_0` ở `(500, 300)` (`conf=0.92`) và `Box_1` ở `(110, 200)` (`conf=0.81`). Kalman dự đoán `#1` quanh `(100, 200)` → `IoU(#1, Box_0) = 0.00`, `IoU(#1, Box_1) = 0.71`. Hungarian ghép `Box_1` vào **`ID #1`** (dù nó đứng thứ 2 trong list YOLO), cập nhật vận tốc $\dot{x}_c \approx +10$; còn `Box_0` nhận `ID #2`.
3. **Frame 3 (bị cây che 1 phần, `conf` tụt còn `0.18`):** Kalman dự đoán `#1` sang `(120, 200)`. Ở tầng 2 của ByteTrack/BoT-SORT, box điểm thấp tại `(121, 200)` có `IoU = 0.92` nên vẫn giữ đúng **`ID #1`**. Nếu bị che kín hẳn, tracker giữ `#1` trong `track_buffer` (`30` frame ≈ `1s`) chứ không xóa ngay.
4. **Frame 4 (ra khỏi vùng che tại `(130, 200)`):** Kalman đã dịch dự đoán sang `(130, 200)`, khớp thẳng với box mới → giữ nguyên **`ID #1`**, không bị nhảy sang `#3`.

---

## 4. So sánh 5 thuật toán MOT & vai trò của CMC trên UAV

| Thuật toán | Bài báo | Cơ chế chính | Ưu điểm | Hạn chế trên UAV |
| :--- | :--- | :--- | :--- | :--- |
| **SORT** | `13_Bewley2016` | KF 7D + Hungarian theo IoU | Nhẹ, nhanh (`>200 FPS`), dễ làm baseline | Nhảy ID nhiều khi che khuất hoặc drone xoay |
| **DeepSORT** | `14_Wojke2017` | KF 8D + Mahalanobis + Re-ID Cosine + Cascade | Giảm ~45% `IDSW` sau che khuất dài | Thêm mạng Re-ID chậm hơn; vật `<32px` quá mờ nên Re-ID kém hiệu quả |
| **ByteTrack** | `15_Zhang2022` | KF + ghép 2 tầng (`D_high` → `D_low`) | Nhanh, giữ ID tốt khi mờ/khuất 1 phần, không cần Re-ID | Không có bù chuyển động camera (CMC) |
| **OC-SORT** | `16_Cao2023` | KF lấy quan sát làm trung tâm (`ORU`, `OCM`, `OCR`) | Chống trôi Kalman khi vật đổi hướng hoặc khuất lâu | Nên kết hợp thêm CMC khi drone rung mạnh |
| **BoT-SORT** | `17_Aharon2022` | KF 8D + **CMC** + ByteTrack 2 tầng + tùy chọn Re-ID | **Phù hợp nhất cho UAV**, tích hợp sẵn trong Ultralytics (`botsort.yaml`) | Bước CMC tốn thêm vài ms/frame (nên chọn `sparseOptFlow`) |

### Vì sao cần Camera Motion Compensation (CMC) trên drone?
Khi drone xoay góc chỉ $2^\circ$, toàn khung hình có thể trượt `50–100 px` trong 1 frame - lớn hơn cả chiều ngang một chiếc xe hay người. Nếu không bù chuyển động nền, box dự đoán của Kalman bị lệch hẳn (`IoU = 0`), làm cả khung hình đồng loạt nhảy ID.

**BoT-SORT** ước lượng ma trận biến đổi Affine $M_{k-1}^k = [A_{2\times 2} \mid T_{2\times 1}]$ giữa nền 2 frame liên tiếp (*sparse optical flow + RANSAC*), rồi chiếu trạng thái Kalman sang tọa độ frame mới trước khi ghép cặp:
$$\hat{\mathbf{x}}'_{k|k-1} = \tilde{M}_{k-1}^k \hat{\mathbf{x}}_{k|k-1} + \tilde{T}_{k-1}^k, \qquad P'_{k|k-1} = \tilde{M}_{k-1}^k P_{k|k-1} (\tilde{M}_{k-1}^k)^\top$$

---

## 5. Bộ chỉ số đánh giá Tracking

*Tham chiếu: Luiten et al. (`18_Luiten2021_HOTA`), Zhu et al. (`08_Zhu2021_VisDrone`).*

| Chỉ số | Công thức / Ý nghĩa |
| :--- | :--- |
| **`HOTA`** | $\sqrt{\text{DetA} \cdot \text{AssA}}$ trung bình theo $\alpha \in [0.05, 0.95]$ - đo cân bằng phát hiện (`DetA`) và giữ ID (`AssA`) |
| `DetA` / `AssA` / `LocA` | Thành phần phân rã của HOTA để biết lỗi nằm ở detector hay ở tracker |
| **`IDSW`** (`IDS`) | Số lần đổi ID của 1 vật thể (`#1 → #3`) - càng gần `0` càng tốt |
| **`IDF1`** (`IDP`, `IDR`) | $\frac{2\cdot\text{IDTP}}{2\cdot\text{IDTP} + \text{IDFP} + \text{IDFN}}$ - tỷ lệ giữ đúng 1 ID xuyên suốt video |
| `MOTA` / `MOTP` | $1 - \frac{\sum(\text{FN}+\text{FP}+\text{IDSW})}{\sum \text{GT}}$ - chuẩn CLEAR-MOT cổ điển |
| `Frag` / `MT` / `ML` | Số lần đứt quỹ đạo; tỷ lệ bám $\ge 80\%$ / $< 20\%$ thời gian xuất hiện |

---

## 6. Kế hoạch áp dụng trong dự án

1. Gắn trọng số fine-tune mới nhất (`weights/finetuned/v3_al508/weights/best.pt`, `conf = 0.35`) vào **ByteTrack** (`bytetrack.yaml`) và **BoT-SORT có CMC** (`botsort.yaml`, `gmc_method: sparseOptFlow`, `track_buffer: 30`).
2. So sánh `HOTA`, `IDF1`, `MOTA`, `IDSW`, `FPS_e2e` trên file `gt/gt.txt` xuất từ CVAT (và trên tập `val/`/`test/` độc lập sau khi xuất nhãn).
3. Thử nghiệm bật/tắt `with_reid` trên BoT-SORT để xem trên ảnh UAV nhiều vật `< 32×32 px`, bật Re-ID có lợi cho `IDF1/IDSW` hay chỉ làm giảm `FPS_e2e`.
