# Báo cáo Tiến độ Tuần 1 — Khảo sát Lý thuyết, Quy ước Thực nghiệm & Chạy Thử Baseline YOLO11m trên Video UAV

> **Nhánh phát triển:** `feature/week_1` (đã hoàn tất và gộp vào `main`).
>
> **Lưu ý về biến thể mô hình:** Video demo trong `outputs/yolo11m_visdrone_det_img1280_visdrone_custom/` được chạy bằng mô hình **YOLO11m Object Detection** (`yolo11m_visdrone`, tệp trọng số `weights/pretrained/yolo11m_visdrone.pt`, dự đoán hộp bao *bounding box* trên bộ nhãn VisDrone 10 lớp) — **không phải** biến thể Instance Segmentation (`yolo11-seg`).

---

## 1. Mục tiêu & Phạm vi công việc Tuần 1

1. **Thiết lập nền tảng dự án & môi trường thực thi:**
   - Khởi tạo kho mã nguồn `uav_vod` (`src/uav_vod/`, `tools/`, `configs/`, `tests/`), cấu hình môi trường GPU (`NVIDIA GeForce RTX 3060 Laptop GPU`, PyTorch, Ultralytics, OpenCV, `pytest`).
2. **Khảo sát tài liệu khoa học & chuẩn hóa hệ thống chỉ số đánh giá:**
   - Tổng hợp **18 bài báo cốt lõi** về UAV Object Detection / Video Object Detection (`docs/papers/Detection/`, 11 bài) và Kalman Filter / Multi-Object Tracking (`docs/papers/Tracking/`, 7 bài) tại [docs/papers/README.md](../papers/README.md), [references.md](../papers/references.md) và [papers_summary.md](../papers/papers_summary.md).
   - Ban hành quy ước thực nghiệm và bộ chỉ số đánh giá chuẩn cho Detection (`mAP@50`, `mAP@50:95`, `Precision`, `Recall`, `F1`, `Small-Object Recall < 32×32 px`, phân rã lỗi `FP_BG / FP_LOC / FP_CLS / FP_DUP`) và Tracking (`HOTA`, `DetA`, `AssA`, `IDF1`, `IDSW`, `Frag`, `FPS_det / FPS_e2e`) tại [experiment_protocol_and_metrics.md](experiment_protocol_and_metrics.md) và [kalman_filter_and_mot.md](Tracking/kalman_filter_and_mot.md).
   - Tổng hợp mốc chẩn đoán baseline `yolo11m_visdrone` trên chuỗi chuẩn 4K `uav0000268_05773_v` ([baseline_yolo11m_4k.md](Detection/baseline_yolo11m_4k.md)): `mAP@50 = 0.2524`, `Small-Object Recall = 2.43%` (`46 / 1,891`), khẳng định vật thể nhỏ là nút thắt lớn nhất của bài toán UAV.
3. **Chạy thử nghiệm Baseline Video Inference trên video UAV tùy chỉnh (`visdrone_custom.mp4`):**
   - Xây dựng công cụ suy luận video [tools/run_video_inference.py](../../tools/run_video_inference.py) hỗ trợ đo tốc độ `FPS_det / FPS_e2e`, thống kê phân bố kích thước & lớp theo từng khung hình, xuất ảnh chụp mẫu và render video demo trực quan (`demo.mp4`).
   - Chạy thử nghiệm `yolo11m_visdrone` trên toàn bộ video `visdrone_custom.mp4` để đánh giá sơ bộ chất lượng phát hiện *zero-shot* (chưa huấn luyện lại) và phát hiện khoảng cách miền dữ liệu (*domain gap*) phục vụ thiết kế bộ dữ liệu Tuần 2.

---

## 2. Cấu hình chạy thử Video Demo

- **Thư mục kết quả:** `outputs/yolo11m_visdrone_det_img1280_visdrone_custom/` ([summary.json](../../outputs/yolo11m_visdrone_det_img1280_visdrone_custom/summary.json), [per_frame.csv](../../outputs/yolo11m_visdrone_det_img1280_visdrone_custom/per_frame.csv), `samples/` và `demo.mp4` lưu cục bộ).
- **Lệnh tái lập:**
  ```powershell
  python tools/run_video_inference.py --video data/raw/custom_videos/visdrone_custom.mp4 --model-key yolo11m_visdrone --imgsz 1280 --conf 0.25 --nms-iou 0.45 --max-det 500 --half --save-video --sample-interval-sec 25
  ```

| Hạng mục | Giá trị cấu hình |
| :--- | :--- |
| **Video đầu vào** | `data/raw/custom_videos/visdrone_custom.mp4` (`1920 × 1080`, `30.0 FPS`) |
| **Tổng số khung hình / Thời lượng** | `5,746` khung hình / `191.53` giây (`~3 phút 12 giây`) |
| **Mô hình & Trọng số** | `yolo11m_visdrone` (`weights/pretrained/yolo11m_visdrone.pt`, `20.06M` tham số) |
| **Bài toán & Tập tiền huấn luyện** | **Object Detection** (bounding box), pretrained trên **VisDrone** (10 lớp chính, lọc bỏ lớp `10: others`) |
| **Tham số suy luận** | `imgsz = 1280`, `conf ≥ 0.25`, `nms_iou = 0.45`, `max_det = 500`, `FP16 = true` |
| **Tracker** | `null` (chỉ chạy đơn khung hình Detection để đo mốc baseline) |
| **Phần cứng chạy** | `NVIDIA GeForce RTX 3060 Laptop GPU` |

---

## 3. Kết quả định lượng toàn video

### 3.1 Tổng quan phát hiện & Hiệu năng tốc độ

| Chỉ số | Giá trị | Ghi chú |
| :--- | :---: | :--- |
| **Tổng số box phát hiện** | `191,818` | Trên `5,746` khung hình |
| **Mật độ trung bình / Trung vị / P95** | `33.38` / `29.0` / `86.0` box/frame | Biến thiên mạnh theo vùng bay (bến cảng thưa → đường chợ đông) |
| **Khung hình đông nhất (`Peak`)** | `110` box | Frame `5042` (`t = 168.03s`) |
| **Khung hình ít nhất (`Min`)** | `0` box | Frame `317` (`t = 10.53s`), tổng cộng `44` frame có `0` box |
| **Tốc độ suy luận (`FPS_det`)** | **`37.3 FPS`** (`26.84 ms`/frame) | Đạt ngưỡng thời gian thực (`> 30 FPS`) ở tầng detector |
| **Tốc độ toàn ống (`FPS_e2e`)** | **`22.2 FPS`** (`45.07 ms`/frame) | Bao gồm đọc video, suy luận, vẽ HUD và ghi `demo.mp4` (`259.89s` tổng thời gian) |

### 3.2 Phân bố kích thước đối tượng (theo ngưỡng COCO)

| Nhóm kích thước | Số lượng box | Tỷ trọng | Nhận xét |
| :--- | :---: | :---: | :--- |
| **Nhỏ (`< 32 × 32 px`)** | **`116,918`** | **`60.95%`** | Áp đảo hoàn toàn — đặc trưng điển hình của ảnh UAV góc cao |
| **Trung bình (`32² – 96² px`)** | `72,118` | `37.60%` | Tập trung ở xe máy, ô tô, xe tải gần camera hơn |
| **Lớn (`≥ 96 × 96 px`)** | `2,782` | `1.45%` | Rất hiếm, chủ yếu là xe tải/vật thể khi drone bay thấp |

### 3.3 Phân bố theo 10 lớp VisDrone pretrained

| Class ID | Tên lớp VisDrone | Số lượng box | Tỷ trọng (%) | Trung bình / frame | Confidence TB |
| :-: | :--- | :---: | :---: | :---: | :---: |
| `0` | `pedestrian` | `108,748` | `56.69%` | `18.93` | `0.4753` |
| `9` | `motor` | `45,177` | `23.55%` | `7.86` | `0.4742` |
| `1` | `people` | `22,596` | `11.78%` | `3.93` | `0.3772` |
| `6` | `tricycle` | `3,164` | `1.65%` | `0.55` | `0.3945` |
| `2` | `bicycle` | `3,155` | `1.64%` | `0.55` | `0.4482` |
| `5` | `truck` | `3,078` | `1.60%` | `0.54` | `0.5689` |
| `7` | `awning-tricycle` | `3,072` | `1.60%` | `0.53` | `0.4502` |
| `3` | `car` | `1,588` | `0.83%` | `0.28` | `0.5527` |
| `4` | `van` | `1,221` | `0.64%` | `0.21` | `0.4325` |
| `8` | `bus` | `19` | `0.01%` | `0.00` | `0.3348` |
| — | **`boat` (mục tiêu thực tế)** | **`0`** | **`0.00%`** | **`0.00`** | **Không có trong taxonomy VisDrone** |

### 3.4 Mật độ phát hiện theo các phân đoạn thời gian

| Phân đoạn | Số frame | Tổng box | Trung bình / frame | 3 lớp nhiều nhất |
| :--- | :---: | :---: | :---: | :--- |
| `train_0_132s` (`0s – 132s`) | `3,961` | `79,410` | `20.05` | `pedestrian`, `motor`, `people` |
| `buffer_132_135s` (`132s – 135s`) | `89` | `4,059` | `45.61` | `pedestrian`, `motor`, `people` |
| `val_135_152s` (`135s – 152s`) | `511` | `36,783` | `71.98` | `pedestrian`, `motor`, `people` |
| `buffer_152_155s` (`152s – 155s`) | `89` | `6,262` | `70.36` | `pedestrian`, `people`, `motor` |
| `test_155_end` (`155s – 191.5s`) | `1,096` | `65,304` | `59.58` | `pedestrian`, `motor`, `people` |

---

## 4. Sản phẩm đầu ra & Hình ảnh minh họa

Thư mục `outputs/yolo11m_visdrone_det_img1280_visdrone_custom/` lưu trữ đầy đủ sản phẩm chạy thử Tuần 1:
- [summary.json](../../outputs/yolo11m_visdrone_det_img1280_visdrone_custom/summary.json): toàn bộ thống kê định lượng của lượt chạy.
- [per_frame.csv](../../outputs/yolo11m_visdrone_det_img1280_visdrone_custom/per_frame.csv): chuỗi thời gian số lượng phát hiện, lớp và thời gian xử lý của từng khung hình (`5,746` dòng).
- `samples/`: **17 ảnh chụp mẫu** trải đều từ giây `0s` đến `180s` cùng ảnh cao điểm `peak_f5042_t168s_n110.jpg`.
- `demo.mp4` (`~1.44 GB`): video kết quả trực quan hóa đầy đủ kèm HUD (*lưu cục bộ, không đẩy lên Git do giới hạn kích thước `*.mp4`*).

| Giai đoạn bến cảng đầu video (`f=901, t=30s, 9 dets`) | Giai đoạn mật độ cao nhất (`f=5042, t=168s, 110 dets`) |
| :---: | :---: |
| ![Sample f0901](../../outputs/yolo11m_visdrone_det_img1280_visdrone_custom/samples/sample_f0901_t030s_n9.jpg) | ![Peak f5042](../../outputs/yolo11m_visdrone_det_img1280_visdrone_custom/samples/peak_f5042_t168s_n110.jpg) |

---

## 5. Phân tích hạn chế & Khoảng cách miền dữ liệu (Domain Gap)

Qua kiểm tra trực tiếp video demo và số liệu thống kê, mô hình pretrained `yolo11m_visdrone` bộc lộ **4 hạn chế cốt lõi** trên dữ liệu thực tế:

1. **Bỏ sót hoàn toàn lớp tàu thuyền (`boat = 0`):** Đoạn đầu video (khu vực cảng cá / bờ biển) có hàng chục tàu cá, thuyền gỗ, thuyền vó và ca nô nhưng bộ nhãn VisDrone gốc không có lớp `boat`, khiến mô hình không nhận diện được hoặc nhận nhầm sang xe/vật thể nền.
2. **Mất mát nghiêm trọng trên vật thể rất nhỏ (`60.95% < 32×32 px`):** Khi người đi bộ, xe máy ở xa hoặc tàu đậu ngoài khơi có kích thước nhỏ, độ tin cậy suy giảm mạnh và dễ bị mất phát hiện giữa các khung hình liên tiếp (hiện tượng nhấp nháy *flickering*).
3. **Phân mảnh & nhiễu bộ nhãn VisDrone 10 lớp:** Hai lớp `pedestrian` (`56.69%`) và `people` (`11.78%`, conf chỉ `0.3772`) gây chồng lấn định nghĩa không cần thiết; các lớp ít gặp tại bối cảnh video như `tricycle`, `awning-tricycle`, `van`, `bus` tạo ra nhiều dự đoán nhầm (*false positive*).
4. **Chưa thể đánh giá định lượng & chưa có Tracking:** Vì chưa có nhãn chuẩn **Ground Truth (GT)** trên `visdrone_custom.mp4`, Tuần 1 mới dừng ở phân tích định tính và thống kê đầu ra detector, chưa tính được `mAP@50`, `Precision`, `Recall`, `F1` cũng như `HOTA / IDF1 / IDSW`.

---

## 6. Kết luận Tuần 1 & Định hướng sang Tuần 2

- **Hoàn thành Tuần 1:** Đã chốt khung lý thuyết (18 bài báo), chuẩn hóa bộ chỉ số đánh giá, chạy thành công video demo baseline `yolo11m_visdrone` (`37.3 FPS_det`) và định vị rõ các khoảng trống dữ liệu.
- **Chuẩn bị chuyển sang Tuần 2 (`feature/week_2`):**
  1. Chuẩn hóa bộ **6 lớp nhãn tùy chỉnh** phù hợp bối cảnh thực tế (`person`, `boat`, `motorbike`, `bicycle`, `truck`, `car` + `ignore`) trong [configs/visdrone_custom.yaml](../../configs/visdrone_custom.yaml) và [labeling_guidelines_custom.md](Detection/labeling_guidelines_custom.md).
  2. Trích xuất khung hình từ `visdrone_custom.mp4`, dựng hạ tầng gán nhãn **CVAT** cục bộ, tạo nhãn gợi ý tự động (kết hợp `yolo11m_visdrone` + `yolo11s_coco` cho `boat`) và thực hiện gán nhãn **Ground Truth** thủ công chuẩn hóa.
