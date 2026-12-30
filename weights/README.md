# Trọng số Mô hình (`weights/`) — Nguồn gốc & Thay đổi khi Fine-tune

## 1. Kiến trúc gốc

- **Mô hình:** **YOLO11** (`YOLO11m`, `YOLO11s`, `YOLO11n`) của **Ultralytics** *(Jocher & Qiu, 2024; AGPL-3.0)* — https://github.com/ultralytics/ultralytics
- **Phạm vi chỉnh sửa kiến trúc:** Giữ nguyên kiến trúc 231 tầng của `YOLO11m` (`Backbone C3k2/SPPF/C2PSA` tầng `0–10`, `Neck PAN-FPN` tầng `11–22`, đầu `Detect` tầng `23` trên 3 thang `P3/P4/P5`), không sửa mã nguồn lõi `ultralytics`.

---

## 2. Các tệp trọng số tiền huấn luyện (`weights/pretrained/`)

Khai báo tại [configs/models.yaml](../configs/models.yaml):

| Tệp trọng số | Tác giả / Nguồn | Thông số huấn luyện gốc (từ file `.pt`) | Vai trò trong dự án |
| :--- | :--- | :--- | :--- |
| **`yolo11m_visdrone.pt`** *(trọng số gốc chính)* | **`dronefreak`** *(Saumya Saksena)* · https://huggingface.co/dronefreak/visdrone-yolo11m | Train từ `yolo11m.pt` trên **VisDrone** (`11` lớp, `100` epoch, `imgsz=1280`, `batch=8`, `20,061,489` tham số, **không có `boat`**) | Baseline 1 và làm điểm khởi tạo cho cả 3 vòng fine-tune `v1`, `v2_tuned`, `v3_al508` (`11 → 6` lớp) |
| **`yolo11s_coco.pt`** *(đối chứng)* | **Ultralytics `v8.3.0`** · https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt | Train trên **MS COCO** (`80` lớp — có `boat`, `600` epoch, `imgsz=640`, `batch=128`, `9.46M` tham số) | Baseline 2 (so COCO vs VisDrone) & hỗ trợ gợi ý khung `boat` khi gán nhãn ban đầu |
| **`yolo11n_visdrone.pt`** *(bản nhẹ)* | **`dronefreak`** · https://huggingface.co/dronefreak/visdrone-yolo11n | Train trên **VisDrone** (`11` lớp, `100` epoch, `imgsz=1280`, `batch=3`, `2.59M` tham số) | Dự phòng để so tốc độ (`FPS`) vs độ chính xác |

---

## 3. Trọng số thay đổi những gì khi Fine-tune (`yolo11m_visdrone.pt` → `v3_al508`)

Số liệu dưới đây đo trực tiếp bằng cách so sánh từng tensor trong `state_dict` giữa `weights/pretrained/yolo11m_visdrone.pt` và `weights/finetuned/v3_al508/weights/best.pt`:

### 3.1 Thay đầu ra phân loại (`11 → 6` lớp, giảm `3,855` tham số)

Tổng tham số đổi từ **`20,061,489`** → **`20,057,634`** tại đúng **6 tensor cuối của nhánh phân loại `Detect.cv3`**:

| Tensor | Bản gốc (`nc = 11`) | Bản fine-tune (`nc = 6`) | Thang đặc trưng |
| :--- | :---: | :---: | :--- |
| `model.23.cv3.0.2.weight` / `.bias` | `(11, 256, 1, 1)` / `(11,)` | `(6, 256, 1, 1)` / `(6,)` | `P3` (`stride = 8`, vật nhỏ) |
| `model.23.cv3.1.2.weight` / `.bias` | `(11, 256, 1, 1)` / `(11,)` | `(6, 256, 1, 1)` / `(6,)` | `P4` (`stride = 16`, vật vừa) |
| `model.23.cv3.2.2.weight` / `.bias` | `(11, 256, 1, 1)` / `(11,)` | `(6, 256, 1, 1)` / `(6,)` | `P5` (`stride = 32`, vật lớn) |

### 3.2 Chuyển giao trọng số khởi tạo (`cls_remap = True`)

- Nạp nguyên `537` tensor cùng kích thước từ `yolo11m_visdrone.pt` (Backbone, Neck, Box/DFL Head và các lớp Conv trước lớp phân loại cuối).
- Ở lớp phân loại cuối (`Detect.cv3.*.2`):
  - **3 lớp trùng tên kế thừa thẳng hàng trọng số cũ:** `bicycle` (`2 → 3`), `truck` (`5 → 4`), `car` (`3 → 5`).
  - **3 lớp khởi tạo mới:** `person` (gộp từ `pedestrian`/`people`), `motorbike` (đổi từ `motor`), và **`boat`** (lớp mới).

### 3.3 Mở khóa toàn mạng (`freeze = None`) & mức độ thay đổi thực tế

Cả 3 vòng đều fine-tune toàn mạng (`536/537` tensor cùng kích thước + `6` tensor đổi chiều = `20,057,618` tham số có gradient; chỉ giữ cố định `model.23.dfl.conv.weight` `16` tham số là hằng số mặc định của DFL):

| Nhóm tầng (`YOLO11m`) | Tham số cùng shape | Độ lệch L2 `‖W_v3 − W_base‖₂ / ‖W_base‖₂` | Nhận xét |
| :--- | :---: | :---: | :--- |
| Backbone (`layers 0–10`) | `10,374,336` | `20.35%` | Giữ phần lớn đặc trưng góc nhìn UAV, chỉnh nhẹ theo màu nước/ánh sáng |
| Neck PAN-FPN (`layers 11–22`) | `8,305,664` | `32.85%` | Thay đổi khá nhiều để gộp đặc trưng cho tàu đậu sát nhau & người nhỏ |
| Detect Box/DFL (`23.cv2/dfl`) | `861,904` | `11.42%` | Đổi ít nhất vì bản gốc VisDrone vốn định vị khung khá tốt |
| Detect Cls (`23.cv3`, phần cùng shape) | `557,056` | **`56.43%`** | Đổi nhiều nhất (+ 6 tensor cuối đổi `11 → 6`) để học 6 lớp mới gồm `boat` |

---

## 4. Các tệp trọng số sau Fine-tune (`weights/finetuned/`)

*(Đã đẩy đầy đủ 3 tệp `best.pt`, `args.yaml`, `results.csv` và biểu đồ train lên nhánh `feature/week_3`; chỉ bỏ qua `last.pt` trong `.gitignore`.)*

| Vòng | Trọng số tốt nhất | Dữ liệu train | Epoch tốt nhất | Cấu hình |
| :--- | :--- | :--- | :---: | :--- |
| `v1` | `weights/finetuned/v1/weights/best.pt` | `292` ảnh (`394` sau lặp) | `7 / 22` | `AdamW lr0=1e-3`, `nbs=32`, `wd=5e-4`, `cls=0.75` ([YAML](../configs/train_visdrone_custom.yaml)) |
| `v2_tuned` | `weights/finetuned/v2_tuned/weights/best.pt` | `292` ảnh (`545` sau lặp `4×/3×`) | `18 / 43` | `AdamW lr0=4e-4`, `nbs=64`, `wd=1e-3`, `cls=1.0`, `copy_paste=0.25` ([YAML](../configs/train_visdrone_custom_v2.yaml)) |
| **`v3_al508`** | `weights/finetuned/v3_al508/weights/best.pt` | **`418` ảnh từ `508` khung** (`547` sau lặp `2×`) | `7 / 32` | `AdamW lr0=4e-4`, `nbs=64`, `wd=1e-3`, `cls=1.0`, thêm `66` `ignore` ([YAML](../configs/train_visdrone_custom_v3.yaml)) |

Xem bảng kết quả đánh giá tại [docs/report/Detection/baseline_and_v1_custom.md](../docs/report/Detection/baseline_and_v1_custom.md).

---

## 5. Tham chiếu bộ dữ liệu nền

- **VisDrone:** P. Zhu et al., *"Detection and Tracking Meet Drones Challenge"*, IEEE TPAMI, 2021 ([PDF](../docs/papers/Detection/08_Zhu2021_VisDrone_Detection_Tracking_TPAMI_2001.06303.pdf)).
- **MS COCO:** T.-Y. Lin et al., *"Microsoft COCO: Common Objects in Context"*, ECCV, 2014.
