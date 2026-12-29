# Quy ước Gán nhãn Dữ liệu — `visdrone_custom.mp4` (6 Lớp Chính + `other`)

Tài liệu thống nhất bộ nhãn, quy tắc vẽ bounding box và quy tắc chia tập dữ liệu ở mức video (**Video-Level Split** chống rò rỉ dữ liệu) với video huấn luyện nguồn `data/raw/custom_videos/train/visdrone_custom.mp4` (`1920×1080`, `30 FPS`, `5,746` frame, `191.53` giây).

---

## 1. Bảng 6 nhãn chính (file cấu hình: `configs/visdrone_custom.yaml`)

| Class ID | Tên nhãn | Định nghĩa & Phạm vi gán nhãn | Quy tắc vẽ Bounding Box |
| :-: | :--- | :--- | :--- |
| `0` | **`person`** | Ngư dân, người đi bộ, tiểu thương, người đứng/ngồi giao dịch hoặc đứng trên thuyền nhìn thấy rõ | Gộp chung cả đứng & ngồi thành 1 lớp `person` duy nhất; ôm gọn thân người kể cả nón lá/mũ đang đội |
| `1` | **`boat`** | Tàu cá lớn neo dọc cầu cảng, thuyền gỗ, thuyền có vó đang chạy hoặc neo đậu trên mặt nước | Ôm gọn **thân tàu + cabin**; **không** kéo khung bao dài theo 2 cần vó / sào mảnh nhô ra mặt nước để giữ IoU chính xác |
| `2` | **`motorbike`** | Xe máy đang di chuyển trên đường/cầu cảng và xe máy đỗ nhìn thấy rõ hình | Ôm gọn xe máy (nếu chở thùng cá/thùng xốp nhỏ gắn liền trên yên thì ôm gọn phần xe; người lái gán thêm 1 box `person` riêng) |
| `3` | **`bicycle`** | Xe đạp di chuyển hoặc đỗ ven cầu cảng (nhận diện qua khung mảnh & bánh nan hoa) | Ôm gọn thân xe đạp; phân biệt rõ với `motorbike`; người đạp xe gán thêm 1 box `person` riêng |
| `4` | **`truck`** | Xe tải thùng kín, xe đông lạnh chở hải sản đậu và di chuyển trên cầu cảng | Ôm trọn **cabin + thùng hàng** thành 1 box thống nhất |
| `5` | **`car`** | Ô tô con, xe bán tải (xuất hiện rải rác ở khu dân cư đầu video và cuối cầu cảng) | Ôm gọn thân xe |

---

## 2. Quy tắc nhóm `other` / `ignore` (không đưa vào 6 lớp đánh giá)

Áp dụng đúng tinh thần vùng bỏ qua (`ignored_regions` & `others`) của benchmark VisDrone để tránh nhiễu nhãn và tránh mất cân bằng lớp cực đoan:

- **Xe chuyên dụng hiếm (`other`):** Xe lu (`road_roller` màu cam-đỏ xuất hiện lẻ tẻ ở đoạn cuối cầu cảng `t=168s–192s`), xe đẩy tay chở thùng cá. Khi gán trên CVAT có thể đánh nhãn `other` (hoặc không gán vào 6 lớp trên; khi xuất tập Train có thể tô xám trung tính `(114, 114, 114)` lên vùng `other/ignore`).
- **Đối tượng ngoài phạm vi (bỏ qua hoàn toàn, không vẽ box):**
  - Đàn chim bay trên trời (`t=0s–24s`).
  - Rổ, thau, xô nhựa, thùng xốp đựng hải sản xếp dọc mặt cầu cảng.
  - Mọi đối tượng quá nhỏ/quá mờ ở đường chân trời (**kích thước `< 12 × 12 px`**).
  - Đám đông người hoặc bãi xe máy dính chùm không thể tách từng cá thể ở rất xa → khoanh 1 vùng **`ignore`** bao quanh khu vực đó.

---

## 3. Quy tắc giữ nhất quán Track ID (khi gán nhãn cho bài toán Tracking)

Nếu gán nhãn theo chuỗi video (khuyến nghị dùng **CVAT** với tính năng *Track mode + Interpolation*):
- Mỗi đối tượng vật lý giữ nguyên **1 `track_id` duy nhất** (`#1` ở frame $t$ → `#1` ở frame $t+1$) xuyên suốt thời gian xuất hiện trong khung hình.
- Nếu đối tượng bị che khuất hoàn toàn (bởi mái tôn, xe tải hoặc người khác) rồi xuất hiện lại, đánh dấu thuộc tính **`occluded`** trong các frame bị khuất và **nối tiếp đúng `track_id` cũ** khi hiện ra lại.
- Nếu đối tượng đi ra khỏi mép ảnh hoàn toàn thì kết thúc track (`outside`).

---

## 4. Quy tắc chia tập Train / Validation / Test (Video-Level Split — Chống Data Leakage)

Theo phản hồi chuyên môn từ Giảng viên về **chống rò rỉ dữ liệu bối cảnh (Video-level Data Leakage)**, cấu trúc chuẩn hóa của dự án tách tập theo **từng video độc lập**:

| Tập | Vị trí video thô (`data/raw/custom_videos/`) | Vị trí dữ liệu đã xuất (`data/processed/visdrone_custom/`) | Vai trò |
| :--- | :--- | :--- | :--- |
| **Train** | `train/visdrone_custom.mp4` | `train/` (**`508` ảnh**, `33.354` box 6 lớp, `66` vùng `ignore`, `gt/gt.txt`) | Nguồn huấn luyện chính (khi chưa có video Val riêng, tách nội bộ `train_splits/bootstrap_v*` có vùng đệm `buffer = 3` để theo dõi hội tụ) |
| **Validation** | `val/` *(để trống — bổ sung video UAV độc lập)* | `val/` *(để trống `images/`, `labels/`, `gt/`)* | Tinh chỉnh siêu tham số, chọn ngưỡng `conf` & checkpoint `best.pt` với `--mode official` |
| **Test** | `test/` *(để trống — bổ sung video UAV độc lập)* | `test/` *(để trống `images/`, `labels/`, `gt/`)* | Đánh giá cuối cùng **Zero Data Leakage** (tuyệt đối không đưa vào huấn luyện) |

*(Ghi chú lịch sử: Ở bước trích khung ban đầu trên CVAT Tuần 2, `visdrone_custom.mp4` từng được chia thành 3 đoạn thời gian `0–132s` / `135–152s` / `155–191.5s` có vùng đệm `3s` qua 6 Jobs; từ vòng Active Learning `v3_al508` trở đi toàn bộ `508` ảnh của video này được gom thống nhất vào `train/`, giải phóng hoàn toàn `val/` và `test/` cho các video UAV mới độc lập.)*
