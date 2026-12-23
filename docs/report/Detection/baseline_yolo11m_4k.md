# Báo cáo Thực nghiệm Baseline Detection — `yolo11m_visdrone` trên Chuỗi 4K `uav0000268_05773_v`

Báo cáo tổng hợp kết quả đánh giá mốc baseline đơn khung hình (chưa huấn luyện lại trên VisDrone-VID, chưa tích hợp tracking) trích xuất trực tiếp từ `outputs/yolo11m_visdrone_img1280_uav0000268_05773_v/summary.json`.

---

## 1. Cấu hình thực nghiệm
- **Mô hình:** `yolo11m_visdrone` (`weights/pretrained/yolo11m_visdrone.pt`, `20.06M` tham số, pretrained trên VisDrone-DET).
- **Chuỗi dữ liệu:** `uav0000268_05773_v` (`VisDrone2019-VID-val`), **`978` khung hình**, độ phân giải gốc **`3840 × 2160` (4K)**.
- **Tham số suy luận & đánh giá:** `imgsz = 1280`, điểm làm việc `conf ≥ 0.25`, chuẩn mAP `conf ≥ 0.001`, `nms_iou = 0.45`, `max_det = 500`, `eval_iou = 0.50`, loại trừ lớp `10: others` và các vùng `ignored_regions` theo chuẩn VisDrone 10 lớp.

---

## 2. Bảng tổng hợp kết quả toàn chuỗi

| Chỉ số | Giá trị | Ghi chú |
| :--- | :---: | :--- |
| **Số khung hình** | `978` | `3840 × 2160` (4K) |
| **GT Object Cardinality** | `13,578` | Trung bình `13.88` đối tượng/frame (`Pred`: `5,206`; `Cardinality MAE`: `8.56`/frame) |
| **TP** | `3,560` | Tại `conf ≥ 0.25`, `IoU ≥ 0.50` |
| **FP** | `1,646` | `FP_BG`: `286` \| `FP_LOC`: `690` \| `FP_CLS`: `670` \| `FP_DUP`: `0` |
| **FN** | `10,018` | `FN_S (<32²)`: `1,845` \| `FN_M (32²–96²)`: `7,922` \| `FN_L (≥96²)`: `251` |
| **Mean IoU (TP)** | `0.8020` | Độ khít hình học trên các dự đoán đúng khá cao |
| **Precision / Recall / F1** | `0.6838` / `0.2622` / `0.3790` | Tại điểm làm việc `conf ≥ 0.25` |
| **mAP@50** | `0.2524` | Chuẩn `conf ≥ 0.001`, `max_det = 500` (tại `conf ≥ 0.25`: `0.1904`) |
| **Small-Object Recall (`<32×32`)** | `0.0243` (`2.43%`) | Chỉ phát hiện đúng `46 / 1,891` vật thể nhỏ |
| **Tốc độ xử lý** | `23.0` (`FPS_det`) / `13.9` (`FPS_e2e`) | `43.41 ms`/frame (suy luận) \| `71.94 ms`/frame (toàn ống xử lý) |

---

## 3. Phân tích chi tiết theo lớp (6 lớp xuất hiện trong GT)

| Lớp | GT Cardinality | TP | FP | FN | Precision | Recall | F1 | AP@50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `car` | `8,688` | `2,230` | `1,099` | `6,458` | `0.6699` | `0.2567` | `0.3711` | `0.3386` |
| `van` | `2,066` | `1,103` | `205` | `963` | `0.8433` | `0.5339` | `0.6538` | `0.5492` |
| `people` | `1,093` | `29` | `22` | `1,064` | `0.5686` | `0.0265` | `0.0507` | `0.0997` |
| `pedestrian` | `891` | `11` | `63` | `880` | `0.1486` | `0.0123` | `0.0228` | `0.0066` |
| `tricycle` | `510` | `187` | `10` | `323` | `0.9492` | `0.3667` | `0.5290` | `0.5177` |
| `truck` | `330` | `0` | `162` | `330` | `0.0000` | `0.0000` | `0.0000` | `0.0027` |

*Top cặp nhầm lẫn lớp (`FP_CLS = 670`):* `car → van` (`334`), `truck → van` (`135`), `van → car` (`91`), `bus → van` (`31`), `car → tricycle` (`30`).

---

## 4. Chẩn đoán nguyên nhân gốc & Hướng cải tiến
1. **Nút thắt thu nhỏ độ phân giải 4K (`3840 → 1280`, tỷ lệ giảm `3×`):** Các đối tượng nhỏ (`<32×32 px` trong ảnh 4K, chủ yếu là `pedestrian`, `people` và xe ở xa) bị nén xuống chỉ còn `<10×10 px` khi đưa vào mạng, khiến `Small-Object Recall` tụt xuống `2.43%` và tổng `FN` lên tới `10,018` (`73.8%` tổng GT).
   - *Hướng giải quyết:* Cắt lát ảnh khi huấn luyện & suy luận bằng **SAHI** (`docs/papers/Detection/04_Akyon2022_...pdf`) hoặc bổ sung đầu phát hiện tầng **P2 (`stride = 4`)**.
2. **Nhầm lẫn giữa các lớp xe tương đồng (`FP_CLS = 670`, chiếm `40.7%` tổng FP):** Đặc biệt `truck` có `0` TP do bị nhận nhầm sang `van` (`135` lần), và `car ↔ van` nhầm chéo `425` lần.
   - *Hướng giải quyết:* Fine-tune trên `VisDrone2019-VID-train` theo đúng quy ước `56/7/17` (`configs/train_yolo11m_vid.yaml`) với `train_balanced.txt` (oversampling lớp hiếm) và tăng trọng số loss phân loại `cls = 0.75`.
3. **Lỗi định vị (`FP_LOC = 690`, chiếm `41.9%` tổng FP):** Box dự đoán lệch khỏi ngưỡng `IoU = 0.50` trên các xe di chuyển hoặc bị che khuất một phần.
   - *Hướng giải quyết:* Kết hợp học đa khung thời gian (YOLOV) hoặc bộ bám vết có Kalman Filter + bù chuyển động camera (**BoT-SORT-CMC** — xem chi tiết tại `docs/report/Tracking/kalman_filter_and_mot.md`).
