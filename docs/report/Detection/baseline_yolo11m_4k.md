# Baseline Tham chiếu 4K — `yolo11m_visdrone` trên chuỗi `uav0000268_05773_v`

Kết quả đo nhanh ở Tuần 1 nhằm kiểm tra khả năng của bản gốc `yolo11m_visdrone` trên chuỗi video chuẩn 4K của `VisDrone2019-VID` (chưa fine-tune, chưa bật Tracking).

---

## 1. Thiết lập
- **Mô hình:** `yolo11m_visdrone` (`weights/pretrained/yolo11m_visdrone.pt`, `20.06M` tham số, pretrained VisDrone-DET).
- **Dữ liệu:** chuỗi `uav0000268_05773_v` (`VisDrone2019-VID-val`), `978` khung hình, độ phân giải `3840 × 2160` (4K).
- **Tham số:** `imgsz = 1280`, `conf ≥ 0.25` (`mAP` tại `0.001`), `nms_iou = 0.45`, `max_det = 500`, `IoU = 0.50`, bỏ lớp `10: others` và vùng `ignored_regions` theo chuẩn VisDrone 10 lớp.

---

## 2. Kết quả toàn chuỗi

| Chỉ số | Giá trị | Ghi chú |
| :--- | :---: | :--- |
| Số khung hình | `978` | `3840 × 2160` (4K) |
| GT / Dự đoán | `13,578` / `5,206` | TB `13.88` vật thể/ảnh; lệch đếm MAE `8.56`/ảnh |
| TP | `3,560` | `conf ≥ 0.25`, `IoU ≥ 0.50` |
| FP | `1,646` | Nền `286` · Lệch khung `690` · Nhầm lớp `670` · Trùng `0` |
| FN | `10,018` | Nhỏ `<32²`: `1,845` · Vừa `32²–96²`: `7,922` · Lớn `≥96²`: `251` |
| Mean IoU (TP) | `0.8020` | Box nào bắt được thì độ khớp khá sát |
| Precision / Recall / F1 | `0.6838` / `0.2622` / `0.3790` | Tại `conf ≥ 0.25` |
| mAP@50 | `0.2524` | Tại `conf ≥ 0.001` (`0.1904` tại `conf ≥ 0.25`) |
| Small Recall (`<32×32 px`) | **`2.43%`** (`46 / 1,891`) | Rớt gần hết vật thể nhỏ |
| Tốc độ | `23.0 FPS_det` / `13.9 FPS_e2e` | `43.41 ms` detect / `71.94 ms` toàn ống |

---

## 3. Kết quả theo 6 lớp có mặt trong chuỗi

| Lớp | GT | TP | FP | FN | Precision | Recall | F1 | AP@50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `car` | `8,688` | `2,230` | `1,099` | `6,458` | `0.6699` | `0.2567` | `0.3711` | `0.3386` |
| `van` | `2,066` | `1,103` | `205` | `963` | `0.8433` | `0.5339` | `0.6538` | `0.5492` |
| `people` | `1,093` | `29` | `22` | `1,064` | `0.5686` | `0.0265` | `0.0507` | `0.0997` |
| `pedestrian` | `891` | `11` | `63` | `880` | `0.1486` | `0.0123` | `0.0228` | `0.0066` |
| `tricycle` | `510` | `187` | `10` | `323` | `0.9492` | `0.3667` | `0.5290` | `0.5177` |
| `truck` | `330` | `0` | `162` | `330` | `0.0000` | `0.0000` | `0.0000` | `0.0027` |

*Nhầm lớp chính (`670` ca):* `car → van` (`334`), `truck → van` (`135`), `van → car` (`91`), `bus → van` (`31`), `car → tricycle` (`30`).

---

## 4. Nguyên nhân chính & hướng xử lý
1. **Nén ảnh 4K xuống `1280` (giảm `3×`):** vật nhỏ `<32×32 px` bị thu xuống dưới `10×10 px`, làm `Small Recall` chỉ còn `2.43%` và bỏ sót `73.8%` tổng vật thể.
   - *Cách khắc phục:* cắt lát ảnh kiểu **SAHI** (đã áp dụng khi pre-label CVAT cắt lát 2×2) hoặc bổ sung nhánh `P2` (`stride = 4`).
2. **Nhầm giữa các loại xe giống nhau (`40.7%` tổng FP):** `truck` nhận đúng `0` ca vì bị đẩy sang `van` (`135` lần), `car ↔ van` nhầm `425` lần.
   - *Cách khắc phục:* gộp bộ nhãn gọn hơn (6 lớp cho bài toán thực tế), cân bằng lớp hiếm và tăng trọng số `cls` loss.
3. **Lệch khung trên vật đang chạy (`FP_LOC = 690`, `41.9%` tổng FP):** bổ sung Tracking có Kalman Filter + bù chuyển động camera (**BoT-SORT CMC**, xem [kalman_filter_and_mot.md](../Tracking/kalman_filter_and_mot.md)).
