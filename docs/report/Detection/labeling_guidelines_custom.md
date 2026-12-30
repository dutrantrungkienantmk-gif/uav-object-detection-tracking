# Quy ước Gán nhãn 6 Lớp & Chia Tập (`visdrone_custom`)

Quy ước thống nhất cho toàn bộ quá trình gán nhãn trên CVAT (cấu hình lớp tại [configs/visdrone_custom.yaml](../../../configs/visdrone_custom.yaml)).

---

## 1. 6 nhãn chính

| Class ID | Nhãn | Phạm vi đối tượng | Cách vẽ khung |
| :-: | :--- | :--- | :--- |
| `0` | **`person`** | Người đi bộ, ngư dân, tiểu thương, người trên thuyền, người tắm biển nhìn thấy rõ | Gộp đứng và ngồi thành 1 lớp `person`; ôm gọn người kể cả mũ/nón |
| `1` | **`boat`** | Tàu cá, thuyền gỗ, thuyền thúng/vó đang chạy hoặc neo đậu | Ôm gọn **thân tàu + cabin**; **không** kéo khung theo 2 cần vó hoặc sào dài nhô ra |
| `2` | **`motorbike`** | Xe máy đang chạy hoặc đỗ | Ôm gọn thân xe (kể cả thùng hàng gắn trên yên); người lái vẽ thêm 1 box `person` riêng |
| `3` | **`bicycle`** | Xe đạp đang chạy hoặc đỗ | Ôm gọn xe đạp; người đạp vẽ thêm 1 box `person` riêng |
| `4` | **`truck`** | Xe tải thùng kín, xe đông lạnh | Ôm trọn cabin + thùng hàng thành 1 box |
| `5` | **`car`** | Ô tô con, bán tải | Ôm gọn thân xe |

---

## 2. Quy tắc vùng `ignore` & vật thể bỏ qua

Nguyên tắc chung: **chỉ gán nhãn các vật nhìn rõ bằng mắt thường; vật quá mờ hoặc không xác định chắc chắn là lớp gì thì bỏ qua, không vẽ bừa.**

- **Gán `ignore` (loại khỏi 6 lớp đánh giá):**
  - Xe chuyên dụng hiếm không thuộc 6 lớp (ví dụ xe lu màu đỏ-cam cuối cầu cảng, xe đẩy tay chở cá).
  - Cụm đám đông hoặc bãi xe dính sát nhau ở rất xa (`< 12 × 12 px`) không thể tách từng cá thể → khoanh 1 khung `ignore` gọn quanh cụm đó.
- **Không vẽ box:**
  - Chim bay, rổ/thau/xô/thùng xốp dưới đất hoặc trên thuyền, dù/ghế bãi biển, bóng nước.
  - Vật thể đơn lẻ quá nhỏ/quá mờ ở chân trời (`< 12 × 12 px`).

---

## 3. Quy tắc Track ID trên CVAT

- Mỗi đối tượng giữ nguyên **1 `track_id`** duy nhất từ lúc xuất hiện đến lúc khuất hẳn.
- Nếu vật bị che khuất tạm thời rồi hiện lại, bật trạng thái `occluded` ở các frame bị che và nối tiếp đúng `track_id` cũ.
- Khi vật đi ra khỏi mép ảnh thì kết thúc track (`outside`).
- Với bước lấy mẫu thưa (từ `~0.5s` trở lên giữa 2 frame liên tiếp, góc drone đổi mạnh), không nội suy khung ảo (`max_age = 0`) để tránh tạo box trống trôi trên nền.

---

## 4. Quy tắc chia tập Train / Val / Test (Video-Level Split)

Chia theo **video và địa điểm** để tránh rò rỉ dữ liệu: các video quay cùng một địa điểm (`01+17`, `03+10`, `04+07`, `05+06`, `16+18`) luôn nằm chung trong 1 tập. Chi tiết danh sách 19 video xem tại [data/README.md](../../../data/README.md).

| Tập | Video nguồn (`data/raw/custom_videos/`) | Khung hình (`data/processed/visdrone_custom/`) | Vai trò |
| :--- | :--- | :--- | :--- |
| **`train/`** | `11` video (`415.4s`, `69.9%`), gồm `visdrone_custom.mp4` + 10 video mở rộng | `508` ảnh GT sạch từ `visdrone_custom.mp4` (`33,354` box, `66` `ignore`, `gt/gt.txt`) | Huấn luyện chính (tạm tách `train_splits/bootstrap_v*` có đệm `3` frame khi mới có 1 video GT) |
| **`val/`** | `4` video độc lập (`59.2s`, `10.0%`: `04, 05, 06, 07`) | `81` ảnh đã trích và kiểm định trên CVAT (`Job #27..#30`: `8,205` box + `52` `ignore`), chờ xuất `labels/` | Chọn siêu tham số, ngưỡng `conf` và checkpoint tốt nhất (`--mode official`) |
| **`test/`** | `4` video độc lập (`119.2s`, `20.1%`: `02, 15, 16, 18`) | `151` ảnh đã trích, chưa gán nhãn | Chấm điểm cuối cùng không rò rỉ dữ liệu (không dùng để train hay chọn tham số) |
