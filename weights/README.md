# Weights Directory — Nguồn gốc Trọng số, Trích dẫn & Chi tiết Thay đổi Trọng số

## 1. Kiến trúc nền tảng

- **Mô hình nền:** **YOLO11** (`YOLO11m` / `YOLO11s` / `YOLO11n`) — **Ultralytics** *(Glenn Jocher, Jing Qiu, 2024; giấy phép AGPL-3.0)*.
- **Mã nguồn & tài liệu chính thức:** https://github.com/ultralytics/ultralytics · https://docs.ultralytics.com/models/yolo11/
- **Cam kết kiến trúc:** Giữ nguyên kiến trúc gốc 231 lớp của `YOLO11m` (`Backbone C3k2/SPPF/C2PSA` tầng `0–10`, `Neck PAN-FPN` tầng `11–22`, đầu `Detect` tầng `23` trên 3 thang `P3/P4/P5`), **không sửa mã nguồn lõi thư viện `ultralytics`**.

---

## 2. Danh mục trọng số tiền huấn luyện (`weights/pretrained/`)

Khai báo tập trung tại [configs/models.yaml](../configs/models.yaml):

| Tệp trọng số | Tác giả / Đơn vị phát hành | Nguồn tải trực tiếp | Thông số huấn luyện gốc (xác minh từ header `.pt`) | Vai trò trong dự án |
| :--- | :--- | :--- | :--- | :--- |
| **`yolo11m_visdrone.pt`** *(Trọng số gốc chính)* | **`dronefreak`** *(Saumya Saksena, trên HuggingFace)* | https://huggingface.co/dronefreak/visdrone-yolo11m | Khởi tạo từ `yolo11m.pt` (Ultralytics), huấn luyện trên **VisDrone** (`11` lớp, `100` epoch, `imgsz=1280`, `batch=8`, `20,061,489` tham số, **không có lớp `boat`**) | Chạy thử video demo Tuần 1, mốc **Baseline 1**, và làm trọng số khởi tạo (*Transfer Learning*) cho cả 3 vòng Fine-tune `v1`, `v2_tuned`, `v3_al508` (`11 → 6` lớp) |
| **`yolo11s_coco.pt`** *(Đối chứng & Phụ trợ)* | **Ultralytics** *(phát hành chính thức `v8.3.0`)* | https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt | Huấn luyện trên **MS COCO** (`80` lớp — có sẵn `boat`, `600` epoch, `imgsz=640`, `batch=128`, `9.46M` tham số) | Mốc **Baseline 2** (đối chứng COCO vs VisDrone) & hỗ trợ gợi ý khung `boat` khi pre-label CVAT giai đoạn đầu |
| **`yolo11n_visdrone.pt`** *(Bản nhẹ dự phòng)* | **`dronefreak`** *(Saumya Saksena, trên HuggingFace)* | https://huggingface.co/dronefreak/visdrone-yolo11n | Khởi tạo từ `yolo11n.pt`, huấn luyện trên **VisDrone** (`11` lớp, `100` epoch, `imgsz=1280`, `batch=3`, `2.59M` tham số) | Trọng số siêu nhẹ dự phòng phục vụ đối chứng độ chính xác vs tốc độ (`FPS`) |

---

## 3. Chi tiết thay đổi trọng số khi Fine-tune (`yolo11m_visdrone.pt` → `visdrone_custom` 6 lớp)

Các thay đổi dưới đây được xác minh trực tiếp bằng so sánh từng tensor trong `state_dict` giữa trọng số gốc `weights/pretrained/yolo11m_visdrone.pt` và trọng số tốt nhất Vòng 3 `outputs/train/yolo11m_visdrone_custom_v3_al508_img1280/weights/best.pt`:

### 3.1 Thay đổi kích thước đầu ra phân loại (`11 → 6` lớp, giảm `3,855` tham số)

Tổng số tham số chuyển từ **`20,061,489`** → **`20,057,634`** (`-3,855` tham số) tại đúng **6 tensor cuối của nhánh phân loại `Detect.cv3`** (3 thang đặc trưng `P3 / P4 / P5`):

| Tensor thay đổi kích thước | Trọng số gốc (`nc = 11`) | Trọng số Fine-tune (`nc = 6`) | Vai trò |
| :--- | :---: | :---: | :--- |
| `model.23.cv3.0.2.weight` / `.bias` | `(11, 256, 1, 1)` / `(11,)` | **`(6, 256, 1, 1)` / `(6,)`** | Phân loại mức `P3` (`stride = 8`, vật thể nhỏ) |
| `model.23.cv3.1.2.weight` / `.bias` | `(11, 256, 1, 1)` / `(11,)` | **`(6, 256, 1, 1)` / `(6,)`** | Phân loại mức `P4` (`stride = 16`, vật thể vừa) |
| `model.23.cv3.2.2.weight` / `.bias` | `(11, 256, 1, 1)` / `(11,)` | **`(6, 256, 1, 1)` / `(6,)`** | Phân loại mức `P5` (`stride = 32`, vật thể lớn) |

### 3.2 Cơ chế chuyển giao & ánh xạ trọng số khởi tạo (`cls_remap = True`, `649/649` mục)

- **Toàn bộ `537` tensor cùng kích thước** (Backbone + Neck + Box/DFL Head + các lớp Conv trước lớp cuối của Cls Head) được nạp nguyên trọng số khởi tạo từ `yolo11m_visdrone.pt`.
- **Ánh xạ tự động `3/6` hàng lớp khớp tên ở lớp phân loại cuối (`Detect.cv3.*.2`):**
  - **3 lớp kế thừa trực tiếp hàng trọng số từ VisDrone:** `bicycle` (`2 → 3`), `truck` (`5 → 4`), `car` (`3 → 5`).
  - **3 lớp khởi tạo mới hoàn toàn ở lớp phân loại cuối:** `person` (tách khỏi tên gốc `pedestrian`/`people`), `motorbike` (tách khỏi tên gốc `motor`), và **`boat`** (lớp hoàn toàn mới không có trong VisDrone).

### 3.3 Chiến lược mở khóa toàn mạng (*Full Fine-tuning*) & Mức độ biến đổi trọng số thực tế

Trong cả 3 vòng huấn luyện (`v1`, `v2_tuned`, `v3_al508`), dự án áp dụng **mở khóa toàn mạng (`freeze = None`, không đóng băng Backbone/Neck)**:
- **Tensor giữ nguyên cố định (`1 / 537`):** duy nhất hằng số chiếu `model.23.dfl.conv.weight` (`16` tham số, đóng băng mặc định theo thiết kế DFL của YOLO11).
- **Tensor được cập nhật trong quá trình huấn luyện (`536 / 537` tensor cùng shape + `6` tensor đổi chiều = `20,057,618` tham số có gradient):**

| Nhóm tầng mô hình (`YOLO11m`) | Số tham số cùng shape | Độ lệch tương đối `‖W_v3 − W_base‖₂ / ‖W_base‖₂` | Ý nghĩa thích nghi miền UAV ven biển |
| :--- | :---: | :---: | :--- |
| **Backbone (`layers 0–10`)** | `10,374,336` | **`20.35%`** | Giữ phần lớn đặc trưng góc nhìn UAV từ VisDrone, tinh chỉnh vừa phải theo ánh sáng/mặt nước |
| **Neck PAN-FPN (`layers 11–22`)** | `8,305,664` | **`32.85%`** | Thích nghi mạnh việc trộn đặc trưng đa tỷ lệ cho tàu neo sát nhau & người nhỏ trên cầu cảng |
| **Detect Box/DFL Head (`23.cv2/dfl`)** | `861,904` | **`11.42%`** | Ít thay đổi nhất do khả năng hồi quy khung UAV của mô hình VisDrone đã rất tốt |
| **Detect Cls Head (`23.cv3`, phần cùng shape)** | `557,056` | **`56.43%`** | **Biến đổi mạnh nhất** (+ 6 tensor cuối đổi chiều `11 → 6`) để học phân biệt 6 lớp mới gồm `boat` |

---

## 4. Danh mục trọng số tự huấn luyện trên `visdrone_custom` (6 lớp)

Các trọng số sau Fine-tune (đều khởi tạo sạch từ `weights/pretrained/yolo11m_visdrone.pt`, `20,057,634` tham số, `nc = 6`) được lưu cục bộ theo từng vòng trong `outputs/train/` *(bỏ qua trên Git do dung lượng nặng ~40 MB/tệp)*:

| Vòng huấn luyện | Đường dẫn trọng số tốt nhất | Dữ liệu train | Epoch tốt nhất | Cấu hình chính |
| :--- | :--- | :--- | :---: | :--- |
| **Vòng 1 (`v1`)** | `outputs/train/yolo11m_visdrone_custom_v1_img1280/weights/best.pt` | `292` ảnh (`394` sau lặp `2×`) | `Epoch 7 / 22` | `AdamW lr0=1e-3`, `nbs=32`, `wd=5e-4`, `cls=0.75` ([YAML](../configs/train_visdrone_custom.yaml)) |
| **Vòng 2 (`v2_tuned`)** | `outputs/train/yolo11m_visdrone_custom_v2_tuned_img1280/weights/best.pt` | `292` ảnh (`545` sau lặp `4×/3×`) | `Epoch 18 / 43` | `AdamW lr0=4e-4`, `nbs=64`, `wd=1e-3`, `cls=1.0`, `copy_paste=0.25` ([YAML](../configs/train_visdrone_custom_v2.yaml)) |
| **Vòng 3 (`v3_al508`)** *(Mới nhất)* | `outputs/train/yolo11m_visdrone_custom_v3_al508_img1280/weights/best.pt` | **`418` ảnh từ `508` khung AL** (`547` sau lặp nhẹ `2×`) | `Epoch 7 / 32` | `AdamW lr0=4e-4`, `nbs=64`, `wd=1e-3`, `cls=1.0`, bổ sung cầu cảng + `66` vùng `ignore` ([YAML](../configs/train_visdrone_custom_v3.yaml)) |

Xem bảng kết quả đánh giá định lượng đầy đủ tại [docs/report/Detection/baseline_and_v1_custom.md](../docs/report/Detection/baseline_and_v1_custom.md).

---

## 5. Trích dẫn học thuật tập dữ liệu nền
- **VisDrone:** P. Zhu et al., *"Detection and Tracking Meet Drones Challenge"*, IEEE TPAMI, 2021 ([PDF](../docs/papers/Detection/08_Zhu2021_VisDrone_Detection_Tracking_TPAMI_2001.06303.pdf)).
- **MS COCO:** T.-Y. Lin et al., *"Microsoft COCO: Common Objects in Context"*, ECCV, 2014.
