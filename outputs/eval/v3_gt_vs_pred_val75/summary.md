# Kết quả đánh giá `v3_al508` — 75 khung hình (`bootstrap_v3_val`)

- **Model:** `yolo11m_visdrone_custom_v3_al508_img1280/weights/best.pt`
- **Nguồn:** `bootstrap_v3_val.txt` (`75` ảnh `1920×1080`, trung bình `61.43` vật thể/ảnh)
- **Thiết lập:** `imgsz=1280` · `conf=0.35` (`mAP` đo tại `0.001`) · `IoU=0.50` · `NMS=0.45` · `max_det=500`
- **Tốc độ:** `28.9 ms/ảnh` (`34.6 FPS`)
- **Dữ liệu gốc:** [summary.json](./summary.json) · [per_frame.csv](./per_frame.csv) · [ảnh đối chiếu](./gt_vs_pred/)

---

## 1. Đối chiếu GT vs Dự đoán

```text
Thực tế (GT)  : 4,607 vật thể  =  3,174 bắt đúng (TP)  +  1,433 bỏ sót (FN)
Dự đoán (Pred): 4,013 vật thể  =  3,174 bắt đúng (TP)  +    839 báo sai (FP)
```

| Precision | Recall | F1 | mAP@50 (`0.001`) | mAP@50 (`0.35`) | Small Recall (`<32px`) | Mean IoU (TP) | Lệch đếm TB/ảnh |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **79.09%** | **68.90%** | **73.64%** | **79.98%** | 75.12% | 54.11% (`1,212/2,240`) | 77.09% | 8.48 vật thể |

**Chú thích nhanh:**
- **GT / Pred:** tổng vật thể nhãn chuẩn (`4,607`) vs số box mô hình đoán (`4,013`).
- **TP / FP / FN:** bắt đúng (`IoU ≥ 0.50`, đúng lớp) / báo sai / bỏ sót.
- **Precision (`TP/(TP+FP)`):** tỷ lệ đoán đúng trong các box mô hình vẽ ra. **Recall (`TP/(TP+FN)`):** tỷ lệ bắt được trên tổng vật thể thực tế. **F1:** trung bình điều hòa của Precision và Recall.
- **mAP@50:** độ chính xác trung bình 6 lớp tại ngưỡng khớp `IoU = 0.50` (`0.001` là chuẩn benchmark, `0.35` là ngưỡng vận hành thực tế).
- **Mean IoU (TP) / Lệch đếm TB:** độ chồng khít trung bình của các box đúng (`77.09%`) và chênh lệch số lượng trung bình mỗi ảnh (`8.48` vật thể). Box rơi vào vùng `ignore`: `0`.

---

## 2. Kết quả theo từng lớp

| Lớp | GT | Dự đoán | TP | FP | FN | Precision | Recall | F1 | AP@50 | Lệch tâm | Lệch cạnh |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `truck` | 107 | 111 | 106 | 5 | 1 | 95.5% | 99.1% | 97.3% | 99.0% | 2.58 px | 1.97 px |
| `car` | 42 | 42 | 41 | 1 | 1 | 97.6% | 97.6% | 97.6% | 97.6% | 1.16 px | 0.87 px |
| `boat` | 1,163 | 1,097 | 943 | 154 | 220 | 86.0% | 81.1% | 83.5% | 83.5% | 8.08 px | 6.35 px |
| `motorbike` | 1,366 | 1,179 | 965 | 214 | 401 | 81.9% | 70.6% | 75.8% | 79.7% | 3.42 px | 2.84 px |
| `bicycle` | 9 | 5 | 5 | 0 | 4 | 100.0% | 55.6% | 71.4% | 55.6% | 1.80 px | 1.24 px |
| `person` | 1,920 | 1,579 | 1,114 | 465 | 806 | 70.6% | 58.0% | 63.7% | 64.6% | 2.15 px | 1.79 px |
| **Tổng / TB** | **4,607** | **4,013** | **3,174** | **839** | **1,433** | **79.1%** | **68.9%** | **73.6%** | **80.0%** | **4.30 px** | **3.46 px** |

Độ lệch khung trên `3,174` box đúng (ảnh `1920×1080`):
- **Lệch tâm:** TB `4.30 px` · Trung vị `2.45 px` · P90 `9.40 px`
- **Lệch 4 cạnh:** TB `3.46 px` · Trung vị `2.21 px`

---

## 3. Lỗi nằm ở đâu?

### Báo sai — `839` FP

```text
Nhầm nền (background)   ██████████░░░░░░░░░░   426  (50.8%)
Lệch khung (IoU < 0.5)  █████████░░░░░░░░░░░   358  (42.7%)
Nhầm lớp (class)        █░░░░░░░░░░░░░░░░░░░    42  ( 5.0%)
Trùng box (duplicate)   ▏░░░░░░░░░░░░░░░░░░░    13  ( 1.5%)
```

Các ca nhầm lớp (`42` ca): `motorbike` ← `person` (**31**), `motorbike` ← `bicycle` (3), `person` ← `motorbike` (3), `motorbike` ← `boat` (3), `boat` ← `motorbike` (2).

### Bỏ sót — `1,433` FN

```text
Nhỏ (< 32×32 px)        ██████████████░░░░░░ 1,028  (71.7%)
Vừa (32–96 px)          █████░░░░░░░░░░░░░░░   353  (24.6%)
Lớn (≥ 96×96 px)        █░░░░░░░░░░░░░░░░░░░    52  ( 3.6%)
```

*Lưu ý sai số GT:* nhãn vẽ tay trên vật nhỏ góc UAV thường có biên độ lệch tự nhiên ~2–4 px, kéo theo một phần ca `FP` lệch khung (`42.7%`) và `FN` tương ứng; các chỉ số trên mang tính tương đối khi xét tuyệt đối, nhưng ổn định khi so sánh nhiều mô hình trên cùng bộ GT và ngưỡng `IoU = 0.50`.

---

## 4. So sánh 3 đoạn cảnh (từ `per_frame.csv`)

| Đoạn cảnh | Số ảnh | GT | Dự đoán | TP | FP | FN | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Khối 1 (`1112–1255`, thoáng) | 14 | 324 | 331 | 285 | 46 | 39 | 86.1% | 88.0% | 87.0% |
| Khối 2 (`3466–3961`, cầu cảng đông) | 46 | 3,598 | 3,047 | 2,339 | 708 | 1,259 | 76.8% | 65.0% | 70.4% |
| Khối 3 (`5421–5575`, cuối cầu cảng) | 15 | 685 | 635 | 550 | 85 | 135 | 86.6% | 80.3% | 83.3% |

### Ảnh đối chiếu thực tế

Màu trên ảnh: **xanh lá** = GT · **xanh dương** = TP · **vàng** = FN (bỏ sót) · **đỏ** = FP nền · **cam** = FP lệch khung.

**Khối 1 — `frame_1167` (`GT 23` · `Pred 24` · `TP 22` · `FP 2` · `FN 1` · `F1 93.6%`)**
![frame_1167](./gt_vs_pred/006_train_frame_1167_gt_vs_pred.jpg)

**Khối 2 — `frame_3862` (`GT 81` · `Pred 70` · `TP 58` · `FP 12` · `FN 23` · `F1 76.8%`)**
![frame_3862](./gt_vs_pred/051_train_frame_3862_gt_vs_pred.jpg)

**Khối 3 — `frame_5520` (`GT 49` · `Pred 45` · `TP 42` · `FP 3` · `FN 7` · `F1 89.4%`)**
![frame_5520](./gt_vs_pred/070_test_frame_5520_gt_vs_pred.jpg)
